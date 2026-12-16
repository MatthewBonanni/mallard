/**
 * @file flamelet.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tabulated chemistry in the solver: the flamelet/progress-variable gas
 *        (docs/design/flamelet.md, section 5), whose transported mixture
 *        fraction Z and progress variable C look up the thermodynamics
 *        (saghafian2015), transport and the progress source in a table.
 * @version 0.1
 * @date 2026-11-20
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef FLAMELET_H
#define FLAMELET_H

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "common_typedef.h"
#include "input.h"

#include "flamelet_table.h"
#include "report.h"

namespace flamelet {

/**
 * @brief Thermodynamics of a table point after Saghafian, Terrapon & Pitsch
 *        (2015), from the fields T0, E0, R, GAMMA0, A_GAMMA: gamma(T) = gamma0 + a_gamma (T - T0),
 *        cv = R / (gamma - 1), e(T) = e0 + int_T0^T cv dT, inverted in closed form.
 */
struct Thermo {
    double T0 = 0.0, e0 = 0.0, R = 0.0, gamma0 = 0.0, a_gamma = 0.0;

    KOKKOS_INLINE_FUNCTION double gamma(const double T) const { return gamma0 + a_gamma * (T - T0); }

    KOKKOS_INLINE_FUNCTION double cv(const double T) const { return R / (gamma(T) - 1.0); }

    /** @brief T(e) = T0 + (gamma0 - 1) / a_gamma (exp(a_gamma (e - e0) / R) - 1), uniformly accurate as a_gamma -> 0. */
    KOKKOS_INLINE_FUNCTION double temperature(const double e) const {
        const double linear = (gamma0 - 1.0) * (e - e0) / R;
        const double x = a_gamma * (e - e0) / R;
        return T0 + linear * (Kokkos::fabs(x) > 1e-6 ? Kokkos::expm1(x) / x : 1.0 + x * (0.5 + x / 6.0));
    }

    /** @brief e(T) = e0 + R / a_gamma ln((gamma(T) - 1) / (gamma0 - 1)), the inverse of temperature(). */
    KOKKOS_INLINE_FUNCTION double energy(const double T) const {
        const double linear = R * (T - T0) / (gamma0 - 1.0);
        const double y = a_gamma * (T - T0) / (gamma0 - 1.0);
        return e0 + linear * (Kokkos::fabs(y) > 1e-6 ? Kokkos::log1p(y) / y : 1.0 - y * (0.5 - y / 3.0));
    }

    /** @brief h(T) = e(T) + R T. */
    KOKKOS_INLINE_FUNCTION double enthalpy(const double T) const { return energy(T) + R * T; }

    /**
     * @brief int_T0^T cp / T dT, the entropy at T relative to T0 at one pressure: with cp = R + R / (b + a T),
     *        b = gamma0 - 1 - a T0, it is R ln(T / T0) + R / b (ln(T / T0) - ln((gamma(T) - 1) / (gamma0 - 1))).
     */
    KOKKOS_INLINE_FUNCTION double entropy(const double T) const {
        const double log_T = Kokkos::log(T / T0);
        return R * log_T + R / (gamma0 - 1.0 - a_gamma * T0) *
                               (log_T - Kokkos::log1p(a_gamma * (T - T0) / (gamma0 - 1.0)));
    }
};

/** @brief Transport of a table point; every control variable diffuses with rho D = kappa / cp (unity Lewis). */
struct Transport {
    double mu = 0.0, kappa = 0.0, cp = 0.0;
};

/**
 * @brief Device side of the flamelet gas: the FPV map on the record of the
 *        fields the solver reads and the record of the bounds of C, packed
 *        from a table that meets the fpv / saghafian2015 contract, each in its
 *        fields' precision (float32 when all of them are), and in LES each
 *        cell's subgrid variance of Z.
 *        Plain aggregate, captured by value in kernels; empty (inactive) unless
 *        gas = "flamelet". The transported scalars are Z and C, in this order,
 *        then the second moment Z2 (the filtered Z^2) with the transported variance.
 */
template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
struct Gas {
    static constexpr uint32_t Z = 0, C = 1, Z2 = 2;  // scalars of the species block

    FPVRecords<MemorySpace> fpv;
    // The record's fields, in the order of solver_fields()
    uint32_t thermo_fields[5] = {0, 1, 2, 3, 4};  // T0, E0, R, GAMMA0, A_GAMMA
    uint32_t transport_fields[3] = {5, 6, 7};     // MU, KAPPA, CP
    uint32_t source_fields[2] = {8, 9};           // OMEGA_C, RHO0
    Kokkos::View<rtype *, MemorySpace> variance;  // LES: Zvar of each cell (Solver::update_flamelet_variance), else empty
    bool second_moment = false;                   // Z2 is transported

    /** @brief The table fields of the record, in its order. */
    static std::vector<std::string> solver_fields() {
        return {"T0", "E0", "R", "GAMMA0", "A_GAMMA", "MU", "KAPPA", "CP", "OMEGA_C", "RHO0"};
    }

    KOKKOS_INLINE_FUNCTION bool active() const { return fpv.table.active(); }

    /** @brief Scalars given as Z and C (host), completed with Z2 = Z^2 of zero variance if transported. */
    void complete(std::vector<double> & y) const {
        if (second_moment) y[Z2] = y[Z] * y[Z];
    }

    /** @brief The subgrid variance of Z in cell c: 0 without LES. */
    KOKKOS_INLINE_FUNCTION double cell_variance(const uint32_t c) const {
        return variance.extent(0) > 0 ? static_cast<double>(variance(c)) : 0.0;
    }

    /** @brief The table point of a mean Z, its subgrid variance and the mean C. */
    KOKKOS_INLINE_FUNCTION Point<3> locate(const double Z_mean, const double Zvar, const double C_mean) const {
        return fpv.locate(Z_mean, Zvar, C_mean);
    }

    /** @brief The bounds C_MIN and C_MAX of the progress variable at the (Z, SZ) of point p. */
    KOKKOS_INLINE_FUNCTION void progress_bounds(const Point<3> & p, double & C_min, double & C_max) const {
        fpv.progress_bounds(p, C_min, C_max);
    }

    /** @brief Fields fields[0, n) of the record at point p into out[0, n). */
    KOKKOS_INLINE_FUNCTION void evaluate(const Point<3> & p, const uint32_t * fields, const uint32_t n, double * out) const {
        fpv.table.evaluate(p, fields, n, out);
    }

    /** @brief C of the burnt laminar flamelet state (LAMBDA = 1, C_MAX) at Z. */
    KOKKOS_INLINE_FUNCTION double burnt(const double Z_mean) const {
        double C_min, C_max;
        progress_bounds(locate(Z_mean, 0.0, 0.0), C_min, C_max);
        return C_max;
    }

    KOKKOS_INLINE_FUNCTION Thermo thermo(const Point<3> & p) const {
        double v[5];
        evaluate(p, thermo_fields, 5, v);
        return Thermo{v[0], v[1], v[2], v[3], v[4]};
    }

    KOKKOS_INLINE_FUNCTION Transport transport(const Point<3> & p) const {
        double v[3];
        evaluate(p, transport_fields, 3, v);
        return Transport{v[0], v[1], v[2]};
    }

    /**
     * @brief Source of rho C at density rho: the table's OMEGA_C, tabulated at
     *        the flamelet density RHO0, scaled by (rho / RHO0)^2 as a source
     *        second order in density (binary reactions) at the local
     *        temperature and composition.
     */
    KOKKOS_INLINE_FUNCTION double source(const Point<3> & p, const double rho) const {
        double v[2];
        evaluate(p, source_fields, 2, v);
        const double r = rho / v[1];
        return v[0] * r * r;
    }

    /** @brief Normalized progress variable LAMBDA = (C - C_MIN) / (C_MAX - C_MIN) of the table at (Z, Zvar), in [0, 1]. */
    KOKKOS_INLINE_FUNCTION double lambda(const double Z_mean, const double Zvar, const double C_mean) const {
        double C_min, C_max;
        progress_bounds(locate(Z_mean, Zvar, 0.0), C_min, C_max);
        const double span = C_max - C_min;
        const double Lambda = span > 0.0 ? (C_mean - C_min) / span : 0.0;
        return Lambda < 0.0 ? 0.0 : (Lambda > 1.0 ? 1.0 : Lambda);
    }
};

/**
 * @brief Host side of the flamelet gas (physics.gas = "flamelet"): the device
 *        gas and the output fields packed from a table, which it does not keep,
 *        with host conversions for setup (initial and boundary states).
 */
class FlameletModel {
    public:
        /**
         * @brief The closure of the subgrid variance of Z: none (laminar, or LES at zero variance, the default
         *        with a thickened flame), or in LES algebraic or from the transported second moment Z2.
         */
        enum class Variance : uint8_t { NONE, ALGEBRAIC, TRANSPORTED };

        /**
         * @brief From the [physics] table: table (the file, relative to the
         *        working directory); type = "euler" or "navier_stokes"; with
         *        [les], variance = "algebraic" (constant C_Z), "transported" (constant C_chi) or "none".
         */
        static FlameletModel from_input(const Input & input);

        /** @brief From a table read elsewhere (tests). */
        FlameletModel(const Table & table, bool viscous);

        /** @brief The pressure the table was generated at (Pa). */
        double pressure() const { return m_pressure; }
        /** @brief The table's file, as the input names it (empty for a table read elsewhere). */
        const std::string & file() const { return m_file; }
        /** @brief "<name> sha256:<hash>" of the mechanism the table was generated with. */
        const std::string & mechanism() const { return m_mechanism; }
        /** @brief The table's definitions of Z and C: the progress variable's weights and the streams. */
        const Table::Definitions & definitions() const { return m_definitions; }
        /**
         * @brief The fastest laminar flame speed s_L (m/s) and the thinnest thickness delta_L (m) of
         *        an fpi table's flames at zero variance, from its fields SL and DELTA_L; empty for a
         *        table without them.
         */
        const std::optional<std::array<double, 2>> & laminar_flame() const { return m_laminar_flame; }
        const Gas<> & device() const { return gas; }
        const Gas<Kokkos::HostSpace> & host() const { return host_gas; }
        bool viscous() const { return m_viscous; }

        /** @brief The names of the scalars given as composition, Z and C. */
        static std::vector<std::string> scalar_names() { return {"Z", "C"}; }
        /** @brief The transported scalars' names, in the order of the species block: Z, C, and Z2 if transported. */
        std::vector<std::string> species_block() const {
            if (m_variance == Variance::TRANSPORTED) return {"Z", "C", "Z2"};
            return scalar_names();
        }

        /** @brief The table's C at mixture fraction Z for fully burnt (Lambda = 1) laminar (Sz = 0) states. */
        double burnt_progress(double Z) const;

        /** @brief The closure of the subgrid variance of Z. */
        Variance variance() const { return m_variance; }
        /** @brief The constant of the algebraic variance, Zvar = C_Z Delta^2 |grad Z|^2. */
        double variance_constant() const { return m_C_Z; }
        /** @brief The constant of the subgrid dissipation rate, chi_sgs = C_chi (D + D_t) Zvar / Delta^2. */
        double dissipation_constant() const { return m_C_chi; }

        /** @brief Thermodynamics of the table point of (Z, Zvar, C); Zvar = 0 is the laminar flamelet. */
        Thermo thermo(double Z, double C, double Zvar = 0.0) const;

        /**
         * @brief Conservatives and the scalars' partial densities at pressure p,
         *        temperature T, velocity u, mixture fraction Z and progress variable C.
         */
        void conservatives(double p, double T, const double * u, double Z, double C, double * U, double * rhoY) const;

        /** @brief The Riemann surrogates (gamma, e0 = e - cv T) at T, Z and C. */
        void surrogates(double T, double Z, double C, double & gamma, double & e0) const;

        /**
         * @brief The table fields written as output, in the order of outputs(): T_TABLE (the
         *        tabulated temperature T0), HRR if the table has it, and Y_<species> of the
         *        table's species but those named as a transported scalar (Z, C).
         */
        const std::vector<std::string> & output_names() const { return m_output_names; }
        /** @brief The table has HRR, the second of output_names(). */
        bool heat_release() const { return m_heat_release; }

        /**
         * @brief The output fields at density rho, scalars (Z, C) and subgrid variance Zvar into out,
         *        in the order of output_names(); HRR is scaled from the table's density rho0 by
         *        (rho / RHO0)^2, as the source of C.
         */
        void outputs(double rho, double Z, double C, double Zvar, double * out) const;

        /** @brief Display lines for the run log. */
        report::Summary summary() const;

    private:
        Gas<> gas;
        Gas<Kokkos::HostSpace> host_gas;
        bool m_viscous = false;
        std::string m_file;
        std::string m_tags;       // "<model>, <thermodynamics>"
        std::string m_table;      // "<generator>, <n> x <n> x <n> nodes"
        std::string m_mechanism;  // as Table::mechanism()
        double m_pressure = 0.0;
        Table::Definitions m_definitions;
        std::string m_premixed;  // fpi: "<flame> premixed flames, Z from <lean> to <rich>"
        std::optional<std::array<double, 2>> m_laminar_flame;
        std::vector<std::string> m_output_names;
        std::vector<RecordView<3, Kokkos::HostSpace>> m_output_fields;  // after T_TABLE: the fields of m_output_names
        bool m_heat_release = false;  // the first of m_output_fields is HRR
        Variance m_variance = Variance::NONE;
        bool m_les = false;
        double m_C_Z = 0.1;
        double m_C_chi = 2.0;
};

} // namespace flamelet

#endif // FLAMELET_H

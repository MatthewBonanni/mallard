/**
 * @file boundary_fields.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The numbers of boundary conditions given as expressions of x, y, z
 *        and t, evaluated per face and, on the device, at the stage times.
 * @version 0.1
 * @date 2026-10-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef BOUNDARY_FIELDS_H
#define BOUNDARY_FIELDS_H

#include <array>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "kexpr.h"
#include "input.h"
#include "thermo.h"

/** @brief Point in space. */
using Point = std::array<double, N_DIM>;

/**
 * @brief The variables of boundary expressions, by index: x, y, z, t, the
 *        local coordinates of the face (docs/guide/boundary_conditions.md#local-coordinates),
 *        then the columns of the entry's [[boundaries.data]] at the face.
 */
namespace boundary_variable {
constexpr uint16_t T = 3;
constexpr uint16_t N = 4;    // distance to the nearest wall over its largest value on the boundary
constexpr uint16_t N_M = 5;  // distance to the nearest wall [m]
constexpr uint16_t U = 6;    // along the boundary, 0 to 1
constexpr uint16_t U_M = 7;  // u as a length [m]
#if N_DIM == 2
constexpr uint16_t FIRST_DATA = 8;
#else
constexpr uint16_t V = 8;      // across the patch, 0 to 1
constexpr uint16_t V_M = 9;    // v as a length [m]
constexpr uint16_t R = 10;     // v of a ring or a disk
constexpr uint16_t R_M = 11;   // v_m of a ring or a disk
constexpr uint16_t THETA = 12; // 2 pi u of a ring or a disk
constexpr uint16_t FIRST_DATA = 13;
#endif
constexpr uint16_t FIRST_LOCAL = N;
constexpr uint16_t MAX_DATA = 16;  // data columns of an entry, at most
constexpr uint16_t COUNT = FIRST_DATA + MAX_DATA;
} // namespace boundary_variable

/**
 * @brief A face's values of the variables of boundary expressions, by index
 *        (boundary_variable), t's slot unused: its position, its local
 *        coordinates and its data, NaN where they were not computed.
 */
struct FacePoint {
    std::array<double, boundary_variable::COUNT> v;

    FacePoint() { v.fill(0.0); }
    /** @brief The point x, without local coordinates. */
    FacePoint(const Point & x) {  // NOLINT(google-explicit-constructor)
        v.fill(std::numeric_limits<double>::quiet_NaN());
        v[2] = v[boundary_variable::T] = 0.0;
        for (size_t d = 0; d < N_DIM; d++) v[d] = x[d];
    }

    double & operator[](const size_t i) { return v[i]; }
    double operator[](const size_t i) const { return v[i]; }

    Point point() const {
        Point x{};
        for (size_t d = 0; d < N_DIM; d++) x[d] = v[d];
        return x;
    }

    /** @brief The variables at time t, for kexpr. */
    std::array<double, boundary_variable::COUNT> at(const double t) const {
        auto vars = v;
        vars[boundary_variable::T] = t;
        return vars;
    }
};

/** @brief A number of a [[boundaries]] entry, or an expression of x, y, z, t and the local coordinates, compiled. */
class BoundaryValue {
    public:
        BoundaryValue() = default;
        /** @param variables Those of the entry's expressions (variables(entry)). */
        BoundaryValue(const Input & v, const std::string & name, const Dimension & dimension,
                      const std::vector<std::string> & variables = BoundaryValue::variables());

        /** @brief Whether v is an expression rather than a number or a quantity with a unit. */
        static bool is_expression(const Input & v);

        /** @brief The variables of the expressions, by index (boundary_variable): x, y, z, t, then the local coordinates. */
        static const std::vector<std::string> & variables();

        /**
         * @brief The variables of the expressions of a [[boundaries]] entry: variables(), then
         *        the variables of its [[boundaries.data]], <name>_<column>, from the files' headers.
         */
        static std::vector<std::string> variables(const Input & entry);

        /**
         * @brief The data entries of a [[boundaries]] entry: its [[boundaries.data]],
         *        then, if its turbulence.profile names a file, the entry it stands for
         *        (name "profile", the columns of the precursor's mean and stresses).
         */
        static std::vector<Input> data_entries(const Input & entry);

        /** @brief The name of the data entry turbulence.profile reads, or "" if it has none. */
        static std::string profile_data(const Input & entry);

        /** @brief Adds to the error for an unknown symbol: a local coordinate of the other dimension, or a unit. */
        static std::string hint(const std::string & symbol);

        bool varies() const { return program && !program->is_constant(); }
        bool depends_on_time() const { return program && program->uses(3); }
        double at(const FacePoint & x, double t) const;

        /** @brief The compiled value (a constant for a number); null if absent. */
        const std::shared_ptr<kexpr::Program> & compiled() const { return program; }

    private:
        std::shared_ptr<kexpr::Program> program;
};

/**
 * @brief The `direction` of a [[boundaries]] entry: N_DIM numbers, or N_DIM
 *        components of which some are expressions of x, y, z, t, normalized
 *        where they are evaluated.
 */
class DirectionKey {
    public:
        DirectionKey() = default;
        /** @brief Read entry.direction, which must be present. */
        DirectionKey(const Input & entry, const std::string & where);

        /** @brief Whether entry.direction has an expression among its components. */
        static bool is_expression(const Input & entry);

        bool constant() const { return components.empty(); }
        bool depends_on_time() const;

        /** @brief The unit direction at x and t; an error if it is zero there. */
        Point at(const FacePoint & x, double t) const;

        /** @brief The unit direction at x and t, checked to point into the domain at a face of inward normal n_in. */
        Point inward(const FacePoint & x, double t, const Point & n_in) const;

        /** @brief The compiled components (expressions only). */
        const std::vector<BoundaryValue> & programs() const { return components; }

    private:
        std::string where;
        Point value{};                          // unit, if constant
        std::vector<BoundaryValue> components;  // if some component is an expression
};

/**
 * @brief A vector key of a [[boundaries]] entry (u, mass_flux): N_DIM
 *        components, each a number or an expression, or one number or
 *        expression, a magnitude along `direction` (the inward normal of each
 *        face if absent). A vector together with `direction` is an error.
 */
struct VectorKey {
    std::vector<Input> items;  // the components, or the magnitude alone
    bool speed = false;        // a magnitude along direction
    bool directed = false;     // direction given (else the inward normal)
    DirectionKey direction;

    /** @brief Read entry.key; empty items if absent. */
    VectorKey(const Input & entry, const std::string & key, const std::string & where);

    /** @brief The unit direction of the magnitude at x and t on a face of inward normal n_in. */
    Point direction_at(const FacePoint & x, double t, const Point & n_in) const {
        return directed ? direction.at(x, t) : n_in;
    }
};

/**
 * @brief The numbers of a condition that may be expressions: the velocity of
 *        inlet_state, farfield and walls, given as components or as a speed
 *        along a direction; p and T of inlet_state (whose velocity with nscbc
 *        is InletProfile's) and farfield; p0 and T0 of inlet_stagnation;
 *        mass_flux (a number or a vector) and T of inlet_mass_flow, mass_flux
 *        of outlet_mass_flow; T of
 *        wall_isothermal, q of wall_heat_flux and p of outlet_pressure.
 */
class BoundaryFields {
    public:
        /**
         * @brief Value slots: the velocity components (or the speed in the first,
         *        or the mass flux vector), p (p0), T (T0), mass_flux (q of walls).
         */
        enum Slot { SLOT_U = 0, SLOT_P = 3, SLOT_T = 4, SLOT_FLUX = 5, N_SLOTS = 6 };

        /** @brief How the vector of the condition is given: absent, by components, or as a speed along a direction. */
        enum class Vector : uint8_t { NONE, COMPONENTS, SPEED };

        BoundaryFields(const Input & input, const BoundaryCondition & bc, const std::string & where);

        /** @brief Whether some number is an expression: each face then gets a condition of its own. */
        bool varies() const;
        bool depends_on_time() const;

        /**
         * @brief Whether the faces' conditions differ even when no number is an
         *        expression: a speed along the normal or a varying direction, a mass flux vector.
         */
        bool per_face() const {
            return (vector == Vector::SPEED && (!directed || !direction.constant())) ||
                   (type == BoundaryType::INLET_MASS_FLOW && vector == Vector::COMPONENTS);
        }

        /** @brief The temperature the condition prescribes (T, or T0 of inlet_stagnation), 0 if none. */
        double temperature(const FacePoint & x, double t) const;

        /**
         * @brief Write the condition's numbers at x and t into bc; densities of
         *        inlet_state and farfield from p and T with gas constant R.
         * @param n_in Unit inward normal of the face: the direction of a speed
         *        without one, and the normal of a mass flux vector.
         * @param numbers_only Write only the numbers that are not expressions
         *        (the condition before it is split by face).
         */
        void apply(BoundaryCondition & bc, const FacePoint & x, double t, double R, const Point & n_in,
                   bool numbers_only = false) const;

        BoundaryType get_type() const { return type; }
        Vector get_vector() const { return vector; }
        const std::string & get_where() const { return where; }

        /** @brief Whether the condition has a direction of its own (else a speed is along the inward normal). */
        bool is_directed() const { return directed; }

        /** @brief The direction (with is_directed). */
        const DirectionKey & get_direction() const { return direction; }

        /** @brief The direction of a speed at x and t on a face of inward normal n_in. */
        Point speed_direction(const FacePoint & x, double t, const Point & n_in) const {
            return directed ? direction.at(x, t) : n_in;
        }

        /** @brief The value in slot s, null if the condition has none there. */
        const BoundaryValue * slot(int s) const;

        /** @brief The key of slot s in messages. */
        std::string slot_key(int s) const;

        /**
         * @brief Whether the velocity is given in the laboratory frame (frame = "absolute"): the condition
         *        then takes u - omega x r of the rotating frame at each face.
         */
        bool is_absolute() const { return absolute; }

        /** @brief The rotating frame of an absolute velocity. */
        void set_frame(const RotatingFrame & f) { frame = f; }
        const RotatingFrame & get_frame() const { return frame; }

    private:
        BoundaryType type;
        std::string where;
        Vector vector = Vector::NONE;
        bool directed = false;
        DirectionKey direction;
        std::vector<BoundaryValue> u;  // components, or the speed alone; empty if absent
        BoundaryValue p, T, flux;
        bool has_p = false, has_T = false, has_flux = false;
        std::string vector_key, p_key, T_key, flux_key;
        bool absolute = false;
        RotatingFrame frame;

        std::vector<const BoundaryValue *> values() const;
};

/**
 * @brief A mixture composition given as X or Y by species, each a number or
 *        an expression of x, y, z, t, compiled: an optional balance species
 *        takes 1 - sum of the others, else the values are normalized.
 */
struct CompositionPrograms {
    std::vector<uint32_t> species;
    std::vector<std::shared_ptr<kexpr::Program>> fractions;
    int32_t balance = -1;
    bool mole = false;

    bool depends_on_time() const;
};

/**
 * @brief The `profile` (1 if none) and `mdot` of an inlet_mass_flow, one of
 *        them of t, and every face of the inlet on all ranks, in the order of
 *        its area integral.
 */
struct MassFlowProfile {
    std::string where;
    std::shared_ptr<const kexpr::Program> shape;
    std::shared_ptr<const kexpr::Program> mdot;  // of t only
    std::vector<FacePoint> x;      // face centers and local coordinates
    std::vector<double> measure;   // face measures as the flux integral weighs them
};

/** @brief An error a launch found: its index (a face or a profile), kind, time and value. */
struct LaunchError {
    static constexpr uint32_t NONE = ~uint32_t(0);
    uint32_t index;
    int32_t kind;
    double t;
    double v;
};

/**
 * @brief The conditions of the faces whose numbers depend on t, evaluated on
 *        the device at the stage time held in a device scalar, so that a
 *        captured CUDA graph replays them: velocities, densities and
 *        pressures, and for gas mixtures the composition, the thermodynamic
 *        surrogates [gamma, e0] and the transport values (T, X); and the
 *        mass fluxes of inlet_mass_flow profiles of t.
 */
class TimedBoundaryFields {
    public:
        /**
         * @brief Condition i_bc of the face at x, of inward normal n_in, takes
         *        `fields`, and for mixtures `composition` (null: fixed).
         *        Without a face (`at_face` false), x and n_in are 0 and errors
         *        give no position.
         */
        void add(uint32_t i_bc, const FacePoint & x, const Point & n_in, const std::shared_ptr<const BoundaryFields> & fields,
                 const std::shared_ptr<const CompositionPrograms> & composition, bool at_face = true);

        /**
         * @brief The mass flux of conditions `bcs` at x on this rank: mdot(t) spread over the whole inlet by
         *        `profile`, at each stage. Every rank integrates the profile over every face in the same
         *        order, so the fluxes are the same on any rank count with no communication.
         */
        void add(const MassFlowProfile & profile, const std::vector<uint32_t> & bcs, const std::vector<FacePoint> & x);

        /** @brief Copy what add() gathered to the device; call once, after the last add(). */
        void finish();

        bool empty() const { return faces_host.empty() && profiles.empty(); }

        /** @brief The errors of mass-flow profiles found on the device. */
        enum ProfileError { NEGATIVE_PROFILE, ZERO_INTEGRAL, NEGATIVE_MDOT };

        /** @brief The gas of the conditions: the gas constant R of a single gas, or the mixture's tables. */
        struct Gas {
            double R = 0.0;
            bool mixture = false;
            Mixture gas;  // species thermodynamics, or a flamelet table (bc_Y then holds Z, C)
            Kokkos::View<rtype **, Kokkos::LayoutRight> bc_Y;
            Kokkos::View<rtype *[2]> bc_thermo;
            Kokkos::View<rtype **, Kokkos::LayoutRight> transport;  // (T or h, X) per condition; empty if inviscid

            /** @brief Mixtures: [gamma, e0] and the transport values of condition i_bc's composition at T. */
            KOKKOS_INLINE_FUNCTION
            void set_thermo(const uint32_t i_bc, const double T, const double R_bc) const {
                const BoundaryComposition y{bc_Y, static_cast<int32_t>(i_bc)};
                double e, cv;
                gas.e_cv(T, y, e, cv);
                bc_thermo(i_bc, 0) = static_cast<rtype>((cv + R_bc) / cv);
                bc_thermo(i_bc, 1) = static_cast<rtype>(e - cv * T);
                if (transport.extent(0) == 0) return;
                const uint32_t n_species = static_cast<uint32_t>(bc_Y.extent(1));
                transport(i_bc, 0) = static_cast<rtype>(gas.conducted(T, y, 0.0));  // inflow: no subgrid variance
                if (gas.tabulated()) {
                    for (uint32_t i = 0; i < n_species; i++) transport(i_bc, 1 + i) = static_cast<rtype>(y(i));
                    return;
                }
                double moles = 0.0;
                for (uint32_t i = 0; i < n_species; i++) moles += y(i) * gas.thermo.inv_W(i);
                for (uint32_t i = 0; i < n_species; i++) {
                    transport(i_bc, 1 + i) = static_cast<rtype>(y(i) * gas.thermo.inv_W(i) / moles);
                }
            }
        };

        /** @brief The faces' conditions at the time held in `time`. */
        void apply(const Kokkos::View<rtype> & time, const Kokkos::View<BoundaryCondition *> & bcs,
                   const Gas & gas) const;

        /** @brief Throw the InputError of the first number that was not positive, or of an expression stopped
         *         at the iteration limit, if any. */
        void check() const;

        /** @brief Set failed(0) to 1 if check() would throw (kernels only, capturable in a step graph). */
        void flag_error(const Kokkos::View<double *> & failed) const;

    private:
        struct FaceHost {
            uint32_t i_bc;
            uint32_t set;
            FacePoint x;
            Point n_in;
            bool at_face;
        };
        std::vector<std::shared_ptr<const BoundaryFields>> sets;
        std::vector<std::shared_ptr<const CompositionPrograms>> compositions;  // per set
        std::vector<FaceHost> faces_host;

        Kokkos::View<uint32_t *> face_bc;
        Kokkos::View<uint32_t *> face_set;
        Kokkos::View<double *[boundary_variable::COUNT]> face_x;
        // The speed's direction, or the inward normal (of a mass flux vector, or of a direction of t)
        Kokkos::View<double *[N_DIM]> face_direction;
        Kokkos::View<uint8_t *[3]> set_type;            // type, Vector, absolute velocity
        RotatingFrame frame;                            // of absolute velocities
        Kokkos::View<int32_t *[BoundaryFields::N_SLOTS]> set_slot;  // program, -1 if none
        Kokkos::View<int32_t *[4]> set_composition;                 // first, count, balance, mole
        Kokkos::View<int32_t *[N_DIM]> set_direction;               // programs of a direction of t, -1 if none
        Kokkos::View<uint32_t *> composition_species;
        Kokkos::View<uint32_t *> composition_program;
        kexpr::ProgramTable<> programs;
        std::vector<const kexpr::Program *> program_list;  // host, in the table's order
        Kokkos::View<int32_t> error_face;   // 1 + the lowest face whose number was not positive, 0 if none
        Kokkos::View<double[3]> error;      // its time, value and slot (N_SLOTS: composition, N_SLOTS + 1: direction)
        Kokkos::View<LaunchError> launch_error;  // the reductions' results

        // Mass-flow profiles: all inlet faces of profile p are [first(p), first(p + 1)), summed in chunks
        // of CHUNK in order; the faces of this rank take the scale times their value
        static constexpr uint32_t CHUNK = 256;
        std::vector<MassFlowProfile> profiles;
        // This rank's faces: condition, center and profile
        std::vector<uint32_t> profile_bc_host;
        std::vector<FacePoint> profile_x_host;
        std::vector<uint32_t> profile_of_host;
        std::vector<uint32_t> first;            // first inlet face of each profile, then the total
        Kokkos::View<uint32_t *> profile_program;
        Kokkos::View<uint32_t *> profile_mdot;    // program
        Kokkos::View<double *[boundary_variable::COUNT]> inlet_x;
        Kokkos::View<double *> inlet_measure;
        Kokkos::View<uint32_t *[3]> chunk_range;  // profile, first and end face
        Kokkos::View<uint32_t *> profile_chunks;  // first chunk of each profile, then the total
        Kokkos::View<double *> chunk_sum;
        Kokkos::View<double *> profile_scale;
        Kokkos::View<uint32_t *> profile_bc;
        Kokkos::View<uint32_t *> profile_of;
        Kokkos::View<double *[boundary_variable::COUNT]> profile_x;
        Kokkos::View<int32_t> profile_error;          // 1 + the lowest inlet face or profile in error, 0 if none
        Kokkos::View<double[3]> profile_error_value;  // its time, value and ProfileError

        void finish_profiles(std::vector<const kexpr::Program *> & all);
        void apply_profiles(const Kokkos::View<rtype> & time, const Kokkos::View<BoundaryCondition *> & bcs) const;
        void check_profiles() const;
};

/**
 * @brief The exterior states [rho, u, p] of dirichlet faces, expressions of
 *        x, y, z and t, evaluated on the device: those of t at the stage time
 *        held in a device scalar, so that a captured CUDA graph replays them,
 *        the others once.
 */
class DirichletStates {
    public:
        /** @brief Face states `states` (indices into BoundaryData::face_state) at x take the programs W. */
        void add(const std::vector<std::shared_ptr<const kexpr::Program>> & W, const std::vector<int32_t> & states,
                 const std::vector<FacePoint> & x);

        /** @brief Copy what add() gathered to the device and write the states that do not depend on t. */
        void finish(const Kokkos::View<rtype *[N_DIM + 2]> & face_state);

        bool depends_on_time() const { return n_timed > 0; }
        bool empty() const { return faces_host.empty(); }

        /** @brief The states that depend on t, at the time held in `time`. */
        void apply(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM + 2]> & face_state) const;

        /** @brief Throw the InputError of an expression stopped at the iteration limit, if any was. */
        void check() const;

        /** @brief Set failed(0) to 1 if check() would throw (kernels only, capturable in a step graph). */
        void flag_error(const Kokkos::View<double *> & failed) const;

    private:
        struct FaceHost {
            int32_t state;
            uint32_t set;
            FacePoint x;
        };
        std::vector<std::shared_ptr<const kexpr::Program>> host_programs;  // N_DIM + 2 per set
        std::vector<bool> set_timed;
        std::vector<FaceHost> faces_host;
        uint32_t n_timed = 0;  // faces whose states depend on t, first on the device

        Kokkos::View<int32_t *> face_state_index;
        Kokkos::View<uint32_t *> face_set;
        Kokkos::View<double *[boundary_variable::COUNT]> face_x;
        kexpr::ProgramTable<> programs;
};

/**
 * @brief Velocity targets of inlet_state with nscbc that depend on t, evaluated on the
 *        device at a time into a target array (char_target or char_target_next).
 */
class TimedInletTargets {
    public:
        /** @brief Whether the velocity u of a [[boundaries]] entry (a VectorKey, with its direction) depends on t. */
        static bool depends_on_time(const Input & entry, const std::string & where);

        /** @brief Characteristic faces `chars` with centers x and inward normals n_in take the entry's velocity u. */
        void add(const Input & entry, const std::string & where, const std::vector<int32_t> & chars,
                 const std::vector<FacePoint> & x, const std::vector<Point> & n_in);

        /** @brief Copy what add() gathered to the device; call once, after the last add(). */
        void finish();

        bool empty() const { return host_chars.empty(); }

        /** @brief The targets at the time on the device (kernels only, capturable in a step graph). */
        void fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) const;

        /** @brief Throw the InputError of an expression stopped at the iteration limit, or of a direction of t
         *         that was zero or pointed out of the domain, if any was. */
        void check() const;

        /** @brief Set failed(0) to 1 if check() would throw (kernels only, capturable in a step graph). */
        void flag_error(const Kokkos::View<double *> & failed) const;

    private:
        std::vector<std::shared_ptr<kexpr::Program>> host_programs;
        std::vector<std::array<uint32_t, N_DIM>> host_slots;
        std::vector<std::array<int32_t, N_DIM>> host_direction;  // programs of a direction of t, -1 if none
        std::vector<Point> host_scale;  // 1, the direction of a speed, or the inward normal for a direction of t
        std::vector<int32_t> host_chars;
        std::vector<FacePoint> host_x;
        std::vector<std::string> host_where;  // per face

        Kokkos::View<int32_t *> chars;
        Kokkos::View<double *[boundary_variable::COUNT]> x;
        Kokkos::View<uint32_t *[N_DIM]> slots;
        Kokkos::View<int32_t *[N_DIM]> direction;
        Kokkos::View<double *[N_DIM]> scale;
        kexpr::ProgramTable<> programs;
        Kokkos::View<int32_t> error_face;  // 1 + the lowest face whose direction was zero or outward, 0 if none
        Kokkos::View<double[3]> error;     // its time and value along the inward normal (and an unused kind)
        Kokkos::View<LaunchError> launch_error;  // the reduction's result
};

#endif // BOUNDARY_FIELDS_H

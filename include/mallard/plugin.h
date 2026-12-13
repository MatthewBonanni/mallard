/**
 * @file plugin.h
 * @brief Mallard's plugin API: source terms, boundary conditions, SGS models and outputs from a shared library that
 *        the input names (`plugins = [...]`).
 *
 * Build a plugin with `find_package(Mallard)` and link Mallard::plugin2d or Mallard::plugin3d, which define
 * MALLARD_PLUGIN_DIM and MALLARD_PLUGIN_REAL and give Kokkos's compile options without linking Kokkos: the
 * plugin's kernels run on the solver's Kokkos. Guide: docs/guide/plugins.md. Design: docs/design/plugins.md.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#ifndef MALLARD_PLUGIN_H
#define MALLARD_PLUGIN_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>

/** @brief Version of this API: Mallard loads only plugins built against the same. */
#define MALLARD_PLUGIN_API_VERSION 1

#if defined(MALLARD_PLUGIN_DIM)
#define MALLARD_PLUGIN_DIM_VALUE MALLARD_PLUGIN_DIM
#define MALLARD_PLUGIN_REAL_TYPE MALLARD_PLUGIN_REAL
#elif defined(Mallard_DIM)
#define MALLARD_PLUGIN_DIM_VALUE Mallard_DIM
#ifdef Mallard_USE_DOUBLE
#define MALLARD_PLUGIN_REAL_TYPE double
#else
#define MALLARD_PLUGIN_REAL_TYPE float
#endif
#else
#error "Link Mallard::plugin2d or Mallard::plugin3d, which define MALLARD_PLUGIN_DIM and MALLARD_PLUGIN_REAL"
#endif

#define MALLARD_PLUGIN_STRING_(x) #x
#define MALLARD_PLUGIN_STRING(x) MALLARD_PLUGIN_STRING_(x)
#if defined(_LIBCPP_VERSION)
#define MALLARD_PLUGIN_STDLIB "libc++ abi " MALLARD_PLUGIN_STRING(_LIBCPP_ABI_VERSION)
#elif defined(__GLIBCXX__)
#define MALLARD_PLUGIN_STDLIB "libstdc++ cxx11 abi " MALLARD_PLUGIN_STRING(_GLIBCXX_USE_CXX11_ABI)
#else
#define MALLARD_PLUGIN_STDLIB "unknown"
#endif

#if defined(_WIN32)
#define MALLARD_PLUGIN_EXPORT __declspec(dllexport)
#else
#define MALLARD_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {
/**
 * @brief What a plugin was built for, which Mallard checks before calling it: plain C, so that it can be read
 *        from a plugin of any build. Fields are only ever appended.
 */
struct MallardPluginAbi {
    uint32_t struct_size;         ///< sizeof(MallardPluginAbi) of the plugin's build
    int32_t plugin_api;           ///< MALLARD_PLUGIN_API_VERSION
    int32_t dim;                  ///< 2 or 3
    int32_t real_bytes;           ///< sizeof(Real): 8 (double) or 4 (float)
    int32_t kokkos_version;       ///< KOKKOS_VERSION
    const char * execution_space; ///< Kokkos::DefaultExecutionSpace::name()
    const char * host_space;      ///< Kokkos::DefaultHostExecutionSpace::name()
    const char * stdlib;          ///< the C++ standard library and its ABI
    const char * name;            ///< the plugin's name, for the run log
    const char * version;         ///< the plugin's version, for the run log
};
}

namespace mallard::plugin {

/** @brief Spatial dimension of the solver the plugin is built for. */
inline constexpr int dim = MALLARD_PLUGIN_DIM_VALUE;
/** @brief The solver's floating-point type. */
using Real = MALLARD_PLUGIN_REAL_TYPE;
/** @brief Columns of the flow block: rho, rho u (dim), rho E. */
inline constexpr int n_conservative = dim + 2;
/** @brief Where the plugin's kernels run: where the solver's data is. */
using ExecutionSpace = Kokkos::DefaultExecutionSpace;

/**
 * @brief The keys of the plugin's entry in the input ([[sources]] table, ...). Every read is recorded as Mallard's
 *        own reads are: keys no read looks up are errors, and mallard check and the key catalog list the ones read.
 *        Units: a UDUNITS-like unit of the key's SI value ("W", "m", "kg/(m^3 s)", "" if dimensionless); the input
 *        gives a plain number in it or a quantity with any unit of the same dimension ("5 kW").
 */
class Keys {
    public:
        /** @brief A required number, in SI units. */
        virtual double real(std::string_view key, std::string_view unit) = 0;
        /** @brief A number in SI units, or fallback if absent. */
        virtual double real_or(std::string_view key, std::string_view unit, double fallback) = 0;
        /** @brief A required array of numbers, in SI units. */
        virtual std::vector<double> reals(std::string_view key, std::string_view unit) = 0;
        /** @brief A required integer. */
        virtual int64_t integer(std::string_view key) = 0;
        /** @brief An integer, or fallback if absent. */
        virtual int64_t integer_or(std::string_view key, int64_t fallback) = 0;
        /** @brief A required string. */
        virtual std::string string(std::string_view key) = 0;
        /** @brief A string, or fallback if absent. */
        virtual std::string string_or(std::string_view key, std::string_view fallback) = 0;
        /** @brief A boolean, or fallback if absent. */
        virtual bool boolean_or(std::string_view key, bool fallback) = 0;
        /** @brief Whether the entry has key. */
        virtual bool has(std::string_view key) = 0;
        /** @brief The run's species (empty for a single gas), in the order of Cell::Y and Rates::rhoY. */
        virtual std::vector<std::string> species() = 0;
        /** @brief Stops the setup with an input error at key: what is wrong with its value, and how to fix it. */
        [[noreturn]] virtual void fail(std::string_view key, std::string_view message, std::string_view fix) = 0;

        virtual ~Keys() = default;
};

/** @brief A rank-2 array of the solver's, by pointer and strides: (i, j) is data[i * s0 + j * s1]. */
template <class T>
struct Strided {
    T * data = nullptr;
    std::size_t s0 = 0, s1 = 0;

    KOKKOS_INLINE_FUNCTION T & operator()(const std::size_t i, const std::size_t j) const { return data[i * s0 + j * s1]; }
};

/**
 * @brief What a source kernel reads and writes, as Mallard passes it at each launch. The pointers are in the
 *        execution space's memory.
 */
struct SourceLaunch {
    uint32_t n_cells = 0;              ///< owned cells
    uint32_t n_species = 0;            ///< 0 for a single gas
    const uint32_t * gate = nullptr;   ///< device flag: the kernel does nothing while it is 0 (null: it runs)
    const Real * time = nullptr;       ///< device scalar: the time of the stage
    Strided<const Real> U;             ///< (cell, [rho, rho u, rho E])
    Strided<const Real> W;             ///< (cell, [rho, u, p])
    Strided<const Real> x;             ///< (cell, [x, y(, z)]): centroids
    Strided<const Real> Y;             ///< (cell, species): mass fractions
    const double * inv_W = nullptr;    ///< (species): inverse molar masses, kmol/kg
    double R = 0.0;                    ///< single gas: gas constant, J/(kg K)
    double R_universal = 0.0;          ///< mixtures: J/(kmol K)
    const Real * measure = nullptr;    ///< (cell): volumes the flow block's rates are multiplied by; null: per unit volume
    Strided<Real> flow;                ///< (cell, [rho, rho u, rho E]): the rates are added here
    Strided<Real> species;             ///< (cell, species): rates of rho Y_k (per unit volume) are added here
};

/** @brief One cell, as a source's functor sees it. */
class Cell {
    public:
        KOKKOS_INLINE_FUNCTION Cell(const SourceLaunch & launch, const uint32_t c) : l(launch), i(c) {}

        /** @brief The cell's index on this rank. */
        KOKKOS_INLINE_FUNCTION uint32_t index() const { return i; }
        /** @brief The time of the stage, s. */
        KOKKOS_INLINE_FUNCTION Real t() const { return *l.time; }
        /** @brief Component d of the centroid, m. */
        KOKKOS_INLINE_FUNCTION Real x(const int d) const { return l.x(i, static_cast<std::size_t>(d)); }
        /** @brief Density, kg/m^3. */
        KOKKOS_INLINE_FUNCTION Real rho() const { return l.W(i, 0); }
        /** @brief Component d of the velocity, m/s. */
        KOKKOS_INLINE_FUNCTION Real u(const int d) const { return l.W(i, static_cast<std::size_t>(1 + d)); }
        /** @brief Pressure, Pa. */
        KOKKOS_INLINE_FUNCTION Real p() const { return l.W(i, dim + 1); }
        /** @brief Column k of the conservative state [rho, rho u, rho E]. */
        KOKKOS_INLINE_FUNCTION Real U(const int k) const { return l.U(i, static_cast<std::size_t>(k)); }
        /** @brief Number of species, 0 for a single gas. */
        KOKKOS_INLINE_FUNCTION uint32_t n_species() const { return l.n_species; }
        /** @brief Mass fraction of species k. */
        KOKKOS_INLINE_FUNCTION Real Y(const uint32_t k) const { return l.Y(i, k); }
        /** @brief Temperature, K: p / (rho R) with the mixture's gas constant. */
        KOKKOS_INLINE_FUNCTION Real T() const {
            double R = l.R;
            if (l.n_species > 0) {
                double s = 0.0;
                for (uint32_t k = 0; k < l.n_species; k++) s += static_cast<double>(l.Y(i, k)) * l.inv_W[k];
                R = l.R_universal * s;
            }
            return static_cast<Real>(static_cast<double>(p()) / (static_cast<double>(rho()) * R));
        }

    private:
        const SourceLaunch & l;
        uint32_t i;
};

/** @brief The rates a source gives a cell, per unit volume: the functor sets what it adds. */
class Rates {
    public:
        KOKKOS_INLINE_FUNCTION Rates(const SourceLaunch & launch, const uint32_t c) : l(launch), i(c) {}

        Real rho = 0;           ///< mass, kg/(m^3 s)
        Real rhou[dim] = {};    ///< momentum, N/m^3
        Real rhoE = 0;          ///< energy, W/m^3

        /** @brief Adds v (kg/(m^3 s)) to the partial density of species k, and to the mass. */
        KOKKOS_INLINE_FUNCTION void rhoY(const uint32_t k, const Real v) {
            l.species(i, k) += v;
            rho += v;
        }

    private:
        const SourceLaunch & l;
        uint32_t i;
};

/** @brief A source term of the run, as Mallard calls it: one kernel per call (Mallard's side of SourceOf). */
class Source {
    public:
        virtual ~Source() = default;
        /** @brief Enqueues the source's kernel: no fence, no copy to the host, so that step graphs capture it. */
        virtual void add(const SourceLaunch & launch) const = 0;
};

namespace detail {

template <class F>
struct SourceKernel {
    F f;
    SourceLaunch l;

    KOKKOS_FUNCTION void operator()(const uint32_t c) const {
        if (l.gate && !*l.gate) return;
        const Cell cell(l, c);
        Rates r(l, c);
        f(cell, r);
        const Real m = l.measure ? l.measure[c] : Real(1);
        l.flow(c, 0) += r.rho * m;
        for (int d = 0; d < dim; d++) l.flow(c, static_cast<std::size_t>(1 + d)) += r.rhou[d] * m;
        l.flow(c, dim + 1) += r.rhoE * m;
    }
};

} // namespace detail

/**
 * @brief The source of functor F: F(Keys &) reads its parameters once at setup; F's
 *        `KOKKOS_FUNCTION void operator()(const Cell &, Rates &) const` runs in a kernel over the owned cells at
 *        every Runge-Kutta stage. F is copied to the device: trivially copyable, no pointers to host memory.
 */
template <class F>
class SourceOf final : public Source {
        static_assert(std::is_trivially_copyable_v<F>, "a source's functor is copied to the device: make it trivially copyable");
        static_assert(std::is_invocable_v<const F &, const Cell &, Rates &>,
                      "a source's functor needs KOKKOS_FUNCTION void operator()(const Cell &, Rates &) const");

    public:
        SourceOf(F functor, std::string_view type) : f(functor), label("plugin_source_" + std::string(type)) {}
        void add(const SourceLaunch & launch) const override {
            Kokkos::parallel_for(label, Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<uint32_t>>(0u, launch.n_cells),
                                 detail::SourceKernel<F>{f, launch});
        }

    private:
        F f;
        std::string label;
};

/** @brief Makes a source from its entry's keys. */
using SourceFactory = std::unique_ptr<Source> (*)(Keys & keys, std::string_view type);

/**
 * @brief What a boundary kernel reads and writes, as Mallard passes it at each launch. The pointers are in the
 *        execution space's memory.
 */
struct BoundaryLaunch {
    uint32_t n_faces = 0;              ///< the entry's faces on this rank
    const uint32_t * gate = nullptr;   ///< device flag: the kernel does nothing while it is 0 (null: it runs)
    const Real * time = nullptr;       ///< device scalar: the time of the stage
    Strided<const double> x;           ///< (face, [x, y(, z)]): centers
    Strided<const double> normal;      ///< (face, d): unit normal, out of the domain
    const int32_t * row = nullptr;     ///< (face): its row of exterior
    double R = 0.0;                    ///< gas constant, J/(kg K) (single gas)
    double gamma = 0.0;                ///< ratio of specific heats (single gas)
    Strided<const Real> interior;      ///< (face, [rho, u, p]): the state of the face's cell
    uint32_t n_species = 0;            ///< gas mixtures: the run's species (0 for a single gas)
    Strided<const Real> interior_Y;    ///< (face, k): the mass fractions of the face's cell
    const int32_t * composition_row = nullptr;  ///< (face): its row of exterior_Y
    Strided<Real> exterior;            ///< (row, [rho, u, p]): the exterior states are written here
    Strided<Real> exterior_Y;          ///< (composition row, k): the exterior mass fractions are written here
};

/** @brief The state of a boundary face's cell, at the stage. */
struct Interior {
    Real rho = 0;          ///< density, kg/m^3
    Real u[dim] = {};      ///< velocity, m/s
    Real p = 0;            ///< pressure, Pa
};

/** @brief One boundary face, as a boundary's functor sees it. */
class Face {
    public:
        KOKKOS_INLINE_FUNCTION Face(const BoundaryLaunch & launch, const uint32_t k) : l(launch), i(k) {}

        /** @brief The face's index among the entry's faces on this rank. */
        KOKKOS_INLINE_FUNCTION uint32_t index() const { return i; }
        /** @brief The time of the stage, s. */
        KOKKOS_INLINE_FUNCTION Real t() const { return *l.time; }
        /** @brief Component d of the face center, m. */
        KOKKOS_INLINE_FUNCTION double x(const int d) const { return l.x(i, static_cast<std::size_t>(d)); }
        /** @brief Component d of the unit normal, pointing out of the domain. */
        KOKKOS_INLINE_FUNCTION double normal(const int d) const { return l.normal(i, static_cast<std::size_t>(d)); }
        /** @brief The gas constant, J/(kg K) (single gas). */
        KOKKOS_INLINE_FUNCTION double R() const { return l.R; }
        /** @brief The ratio of specific heats (single gas). */
        KOKKOS_INLINE_FUNCTION double gamma() const { return l.gamma; }
        /** @brief The state of the face's cell at the stage: density, velocity and pressure. */
        KOKKOS_INLINE_FUNCTION Interior interior() const {
            Interior w;
            w.rho = l.interior(i, 0);
            for (int d = 0; d < dim; d++) w.u[d] = l.interior(i, static_cast<std::size_t>(1 + d));
            w.p = l.interior(i, dim + 1);
            return w;
        }
        /** @brief Gas mixtures: the number of species (0 for a single gas). */
        KOKKOS_INLINE_FUNCTION int n_species() const { return static_cast<int>(l.n_species); }
        /** @brief Gas mixtures: the mass fraction of species k (in the order of Keys::species) in the face's cell. */
        KOKKOS_INLINE_FUNCTION Real Y(const int k) const { return l.interior_Y(i, static_cast<std::size_t>(k)); }

    private:
        const BoundaryLaunch & l;
        uint32_t i;
};

/**
 * @brief The exterior state of a face, which the functor sets: the flux and the gradients take it, as `dirichlet`'s.
 *        Gas mixtures: its composition Y(k) starts as the face's cell's; the flux carries it where flow enters.
 */
struct Exterior {
    Real rho = 0;          ///< density, kg/m^3
    Real u[dim] = {};      ///< velocity, m/s
    Real p = 0;            ///< pressure, Pa

    /** @brief Gas mixtures: the mass fraction of species k (in the order of Keys::species), to set. */
    KOKKOS_INLINE_FUNCTION Real & Y(const int k) const { return composition(row, static_cast<std::size_t>(k)); }

    Strided<Real> composition;  ///< set by Mallard
    std::size_t row = 0;        ///< set by Mallard
};

/** @brief A boundary condition of the run, as Mallard calls it: one kernel per call (Mallard's side of BoundaryOf). */
class Boundary {
    public:
        virtual ~Boundary() = default;
        /** @brief Enqueues the boundary's kernel: no fence, no copy to the host, so that step graphs capture it. */
        virtual void apply(const BoundaryLaunch & launch) const = 0;
};

namespace detail {

template <class F>
struct BoundaryKernel {
    F f;
    BoundaryLaunch l;

    KOKKOS_FUNCTION void operator()(const uint32_t k) const {
        if (l.gate && !*l.gate) return;
        const Face face(l, k);
        Exterior e;
        if (l.n_species > 0) {
            e.composition = l.exterior_Y;
            e.row = static_cast<std::size_t>(l.composition_row[k]);
            for (uint32_t s = 0; s < l.n_species; s++) e.Y(static_cast<int>(s)) = l.interior_Y(k, s);
        }
        f(face, e);
        const auto r = static_cast<std::size_t>(l.row[k]);
        l.exterior(r, 0) = e.rho;
        for (int d = 0; d < dim; d++) l.exterior(r, static_cast<std::size_t>(1 + d)) = e.u[d];
        l.exterior(r, dim + 1) = e.p;
    }
};

} // namespace detail

/**
 * @brief The boundary condition of functor F: F(Keys &) reads its parameters once at setup; F's
 *        `KOKKOS_FUNCTION void operator()(const Face &, Exterior &) const` runs in a kernel over the entry's faces at
 *        every Runge-Kutta stage and sets each face's exterior state. F is copied to the device: trivially copyable,
 *        no pointers to host memory.
 */
template <class F>
class BoundaryOf final : public Boundary {
        static_assert(std::is_trivially_copyable_v<F>, "a boundary's functor is copied to the device: make it trivially copyable");
        static_assert(std::is_invocable_v<const F &, const Face &, Exterior &>,
                      "a boundary's functor needs KOKKOS_FUNCTION void operator()(const Face &, Exterior &) const");

    public:
        BoundaryOf(F functor, std::string_view type) : f(functor), label("plugin_boundary_" + std::string(type)) {}
        void apply(const BoundaryLaunch & launch) const override {
            Kokkos::parallel_for(label, Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<uint32_t>>(0u, launch.n_faces),
                                 detail::BoundaryKernel<F>{f, launch});
        }

    private:
        F f;
        std::string label;
};

/** @brief Makes a boundary condition from its entry's keys. */
using BoundaryFactory = std::unique_ptr<Boundary> (*)(Keys & keys, std::string_view type);

/** @brief A rank-3 array of the solver's, by pointer and strides: (i, j, k) is data[i * s0 + j * s1 + k * s2]. */
template <class T>
struct Strided3 {
    T * data = nullptr;
    std::size_t s0 = 0, s1 = 0, s2 = 0;

    KOKKOS_INLINE_FUNCTION T & operator()(const std::size_t i, const std::size_t j, const std::size_t k) const {
        return data[i * s0 + j * s1 + k * s2];
    }
};

/**
 * @brief What an SGS model's kernel reads and writes, as Mallard passes it at each launch. The pointers are in the
 *        execution space's memory.
 */
struct SubgridLaunch {
    uint32_t n_cells = 0;              ///< the cells whose eddy viscosity is updated
    const uint32_t * gate = nullptr;   ///< device flag: the kernel does nothing while it is 0 (null: it runs)
    Strided3<const Real> gradient;     ///< (cell, i, j): d u_i / d x_j, i, j < dim
    Strided<const Real> W;             ///< (cell, [rho, u, p])
    Strided<const Real> x;             ///< (cell, [x, y(, z)]): centroids
    const Real * delta = nullptr;      ///< (cell): the filter width, m
    double * D = nullptr;              ///< (cell): the model's operator is written here
};

/** @brief One cell, as an SGS model's functor sees it. */
class SubgridCell {
    public:
        KOKKOS_INLINE_FUNCTION SubgridCell(const SubgridLaunch & launch, const uint32_t c) : l(launch), i(c) {}

        /** @brief The cell's index on this rank. */
        KOKKOS_INLINE_FUNCTION uint32_t index() const { return i; }
        /** @brief Component d of the centroid, m. */
        KOKKOS_INLINE_FUNCTION Real x(const int d) const { return l.x(i, static_cast<std::size_t>(d)); }
        /** @brief Density, kg/m^3. */
        KOKKOS_INLINE_FUNCTION Real rho() const { return l.W(i, 0); }
        /** @brief Component d of the velocity, m/s. */
        KOKKOS_INLINE_FUNCTION Real u(const int d) const { return l.W(i, static_cast<std::size_t>(1 + d)); }
        /** @brief The filter width Delta, m. */
        KOKKOS_INLINE_FUNCTION Real delta() const { return l.delta[i]; }
        /**
         * @brief The resolved velocity gradient as a 3 x 3 tensor, g[a][b] = d u_a / d x_b, 1/s: a 2D gradient is
         *        that of a 3D flow with u_z = d/dz = 0, as for Mallard's own models.
         */
        KOKKOS_INLINE_FUNCTION void gradient(double g[3][3]) const {
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) g[a][b] = 0.0;
            }
            for (int a = 0; a < dim; a++) {
                for (int b = 0; b < dim; b++) {
                    g[a][b] = static_cast<double>(l.gradient(i, static_cast<std::size_t>(a), static_cast<std::size_t>(b)));
                }
            }
        }

    private:
        const SubgridLaunch & l;
        uint32_t i;
};

/** @brief An SGS model of the run, as Mallard calls it: one kernel per call (Mallard's side of SubgridModelOf). */
class SubgridModel {
    public:
        virtual ~SubgridModel() = default;
        /** @brief Enqueues the model's kernel: no fence, no copy to the host, so that step graphs capture it. */
        virtual void evaluate(const SubgridLaunch & launch) const = 0;
};

namespace detail {

template <class F>
struct SubgridKernel {
    F f;
    SubgridLaunch l;

    KOKKOS_FUNCTION void operator()(const uint32_t c) const {
        if (l.gate && !*l.gate) return;
        l.D[c] = f(SubgridCell(l, c));
    }
};

} // namespace detail

/**
 * @brief The SGS model of functor F: F(Keys &) reads its parameters once at setup; F's
 *        `KOKKOS_FUNCTION double operator()(const SubgridCell &) const` runs in a kernel over the cells wherever
 *        Mallard updates the eddy viscosity and returns the model's operator D [1/s]: the eddy viscosity is
 *        nu_t = C^2 Delta^2 D, with C the [les] table's (default 1). F is copied to the device: trivially copyable,
 *        no pointers to host memory.
 */
template <class F>
class SubgridModelOf final : public SubgridModel {
        static_assert(std::is_trivially_copyable_v<F>, "an SGS model's functor is copied to the device: make it trivially copyable");
        static_assert(std::is_invocable_r_v<double, const F &, const SubgridCell &>,
                      "an SGS model's functor needs KOKKOS_FUNCTION double operator()(const SubgridCell &) const");

    public:
        SubgridModelOf(F functor, std::string_view type) : f(functor), label("plugin_sgs_" + std::string(type)) {}
        void evaluate(const SubgridLaunch & launch) const override {
            Kokkos::parallel_for(label, Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<uint32_t>>(0u, launch.n_cells),
                                 detail::SubgridKernel<F>{f, launch});
        }

    private:
        F f;
        std::string label;
};

/** @brief Makes an SGS model from the [les] table's keys. */
using SubgridFactory = std::unique_ptr<SubgridModel> (*)(Keys & keys, std::string_view type);

/**
 * @brief What an output sees when it is due: the run's state on this rank, in the execution space's memory, after
 *        the step. The output may read it with its own kernels (wrap the pointers in unmanaged Kokkos::Views) or copy
 *        it to the host. Nothing runs on the solver's streams meanwhile.
 */
struct OutputContext {
    uint64_t step = 0;                 ///< the step just taken
    double t = 0.0;                    ///< its time, s
    bool last = false;                 ///< the run's end (also called when not due)
    uint32_t n_cells = 0;              ///< owned cells
    uint32_t n_species = 0;            ///< 0 for a single gas
    Strided<const Real> U;             ///< (cell, [rho, rho u, rho E])
    Strided<const Real> rhoY;          ///< (cell, species): partial densities, kg/m^3
    Strided<const Real> x;             ///< (cell, [x, y(, z)]): centroids
    const Real * volume = nullptr;     ///< (cell): volumes, m^3 (2D: per unit depth)
    double R = 0.0;                    ///< single gas: gas constant, J/(kg K)
    double gamma = 0.0;                ///< single gas: ratio of specific heats
    int rank = 0;                      ///< this rank
    int n_ranks = 1;                   ///< ranks of the run
    int comm = 0;                      ///< the run's communicator as MPI_Comm_c2f gives it (MPI_Comm_f2c to use it); 0 without MPI
};

/** @brief An output of the run, as Mallard calls it (Mallard's side of OutputOf). Host code. */
class Output {
    public:
        virtual ~Output() = default;
        /** @brief At every due step, and at the run's end. */
        virtual void write(const OutputContext & context) = 0;
};

/**
 * @brief The output of class F: F(Keys &) reads its parameters once at setup; F's
 *        `void operator()(const OutputContext &)` runs on the host on every rank when the output is due (its entry's
 *        interval or time_interval) and at the run's end (context.last), after the step. It may keep state, write
 *        files and call MPI on context.comm; every rank must make the same collective calls.
 */
template <class F>
class OutputOf final : public Output {
        static_assert(std::is_invocable_v<F &, const OutputContext &>,
                      "an output needs void operator()(const OutputContext &)");

    public:
        explicit OutputOf(Keys & keys) : f(keys) {}
        void write(const OutputContext & context) override { f(context); }

    private:
        F f;
};

/** @brief Makes an output from its entry's keys. */
using OutputFactory = std::unique_ptr<Output> (*)(Keys & keys, std::string_view type);

/** @brief Where a plugin adds its extensions, by the type name the input gives them. */
class Registry {
    public:
        /**
         * @brief Adds the source type: `[[sources]] type = "<type>"` entries are F(keys) (see SourceOf).
         * @param description One line, for mallard check and the run log.
         */
        template <class F>
        void source(std::string_view type, std::string_view description) {
            static_assert(std::is_constructible_v<F, Keys &>, "a source's functor needs a constructor F(Keys &)");
            add_source(type, description, [](Keys & keys, std::string_view t) -> std::unique_ptr<Source> {
                return std::make_unique<SourceOf<F>>(F(keys), t);
            });
        }

        /**
         * @brief Adds the boundary type: `[[boundaries]] type = "<type>"` entries are F(keys) (see BoundaryOf).
         * @param description One line, for mallard check and the run log.
         */
        template <class F>
        void boundary(std::string_view type, std::string_view description) {
            static_assert(std::is_constructible_v<F, Keys &>, "a boundary's functor needs a constructor F(Keys &)");
            add_boundary(type, description, [](Keys & keys, std::string_view t) -> std::unique_ptr<Boundary> {
                return std::make_unique<BoundaryOf<F>>(F(keys), t);
            });
        }

        /**
         * @brief Adds the SGS model: `[les] model = "<type>"` is F(keys) of the [les] table (see SubgridModelOf).
         * @param description One line, for mallard check and the run log.
         */
        template <class F>
        void subgrid_model(std::string_view type, std::string_view description) {
            static_assert(std::is_constructible_v<F, Keys &>, "an SGS model's functor needs a constructor F(Keys &)");
            add_subgrid_model(type, description, [](Keys & keys, std::string_view t) -> std::unique_ptr<SubgridModel> {
                return std::make_unique<SubgridModelOf<F>>(F(keys), t);
            });
        }

        /**
         * @brief Adds the output type: `[[plugin_outputs]] type = "<type>"` entries are F(keys) (see OutputOf).
         * @param description One line, for mallard check and the run log.
         */
        template <class F>
        void output(std::string_view type, std::string_view description) {
            static_assert(std::is_constructible_v<F, Keys &>, "an output needs a constructor F(Keys &)");
            add_output(type, description, [](Keys & keys, std::string_view) -> std::unique_ptr<Output> {
                return std::make_unique<OutputOf<F>>(keys);
            });
        }

        /** @brief What source() calls. */
        virtual void add_source(std::string_view type, std::string_view description, SourceFactory make) = 0;
        /** @brief What boundary() calls. */
        virtual void add_boundary(std::string_view type, std::string_view description, BoundaryFactory make) = 0;
        /** @brief What subgrid_model() calls. */
        virtual void add_subgrid_model(std::string_view type, std::string_view description, SubgridFactory make) = 0;
        /** @brief What output() calls. */
        virtual void add_output(std::string_view type, std::string_view description, OutputFactory make) = 0;

        virtual ~Registry() = default;
};

/** @brief The ABI record of this build (MALLARD_PLUGIN fills it). */
inline MallardPluginAbi abi_of(const char * name, const char * version) {
    return {sizeof(MallardPluginAbi),
            MALLARD_PLUGIN_API_VERSION,
            dim,
            static_cast<int32_t>(sizeof(Real)),
            KOKKOS_VERSION,
            ExecutionSpace::name(),
            Kokkos::DefaultHostExecutionSpace::name(),
            MALLARD_PLUGIN_STDLIB,
            name,
            version};
}

} // namespace mallard::plugin

/**
 * @brief Defines the plugin's entry points, then the body of its registration:
 *
 *     MALLARD_PLUGIN("heat", "1.0.0", registry) { registry.source<HeatBlob>("heat_blob", "A Gaussian heat release"); }
 */
#define MALLARD_PLUGIN(NAME, VERSION, REGISTRY)                                                      \
    extern "C" MALLARD_PLUGIN_EXPORT const MallardPluginAbi * mallard_plugin_abi() {                 \
        static const MallardPluginAbi abi = ::mallard::plugin::abi_of(NAME, VERSION);                \
        return &abi;                                                                                 \
    }                                                                                                \
    extern "C" MALLARD_PLUGIN_EXPORT void mallard_plugin_register(::mallard::plugin::Registry & REGISTRY)

#endif // MALLARD_PLUGIN_H

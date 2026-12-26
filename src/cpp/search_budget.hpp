#pragma once

#include <pybind11/pybind11.h>
#include <exception>
#include "fp_search.hpp"

// The budget of the root searches of a module: FPSearch::search_all throws SearchBudgetExceeded when a search
// lists more vectors (negative: no budget). Each extension module has its own copy, set from Python by
// lattice.enumeration.set_root_search_budget (the default is the same there).
inline long& root_search_budget() {
    static long budget = 1000000;
    return budget;
}

// Binds set_search_budget / search_budget in the module m, and translates SearchBudgetExceeded thrown in this
// module to the Python exception lattice.enumeration.SearchBudgetExceeded
inline void bind_search_budget(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("set_search_budget", [](long budget) { root_search_budget() = budget; }, py::arg("budget"),
          "Sets the largest number of vectors a root search of this module may list (negative: no bound); "
          "use lattice.enumeration.set_root_search_budget, which sets all the modules.");
    m.def("search_budget", []() { return root_search_budget(); }, "The budget of the root searches of this module.");
    py::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const SearchBudgetExceeded& e) {
            py::object cls = py::module_::import("lattice.enumeration").attr("SearchBudgetExceeded");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });
}

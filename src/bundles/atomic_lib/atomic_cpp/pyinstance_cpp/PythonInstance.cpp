// vi: set expandtab ts=4 sw=4:

/*
 * === UCSF ChimeraX Copyright ===
 * Copyright 2022 Regents of the University of California. All rights reserved.
 * The ChimeraX application is provided pursuant to the ChimeraX license
 * agreement, which covers academic and commercial uses. For more details, see
 * <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
 *
 * This particular file is part of the ChimeraX library. You can also
 * redistribute and/or modify it under the terms of the GNU Lesser General
 * Public License version 2.1 as published by the Free Software Foundation.
 * For more details, see
 * <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
 *
 * THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
 * EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
 * LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
 * VERSION 2.1
 *
 * This notice must be embedded in or attached to all copies, including partial
 * copies, of the software or any revisions or derivations thereof.
 * === UCSF ChimeraX Copyright ===
 */

#define PYINSTANCE_EXPORT
#define PYINSTANCE_MAP_EXPORT
#include <vector>

#include "PythonInstance.declare.h"

namespace pyinstance {

// Per-thread LIFO stack for nested AcquireGIL guards. Storing state here
// instead of adding a member keeps sizeof(AcquireGIL) ABI-compatible with
// extensions compiled against ChimeraX-AtomicLibrary 15.0.x headers.
static thread_local std::vector<PyGILState_STATE> gil_states;

AcquireGIL::AcquireGIL() {
    gil_states.push_back(PyGILState_Ensure());
}

AcquireGIL::~AcquireGIL() {
    if (!gil_states.empty()) {
        PyGILState_STATE state = gil_states.back();
        gil_states.pop_back();
        PyGILState_Release(state);
    }
}

PYINSTANCE_IMEX std::map<const void*, PyObject*>  _pyinstance_object_map;

} //  namespace atomstruct

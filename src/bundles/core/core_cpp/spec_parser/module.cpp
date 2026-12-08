// vi: set expandtab ts=4 sw=4:

/*
 * === UCSF ChimeraX Copyright ===
 * Copyright 2022 Regents of the University of California. All rights reserved.
 * The ChimeraX application is provided pursuant to the ChimeraX license
 * agreement, which covers academic and commercial uses. For details see:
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
 * LIMITATIONS ARE DESCRIBED IN THE GNU Lesser General Public LICENSE
 * VERSION 2.1
 *
 * This notice must be embedded in or attached to all copies, including partial
 * copies, of the software or any revisions or derivations thereof.
 * === UCSF ChimeraX Copyright ===
 */

/*
 * Single-pass, linear-time C++11 recursive-descent parser for ChimeraX atom
 * specifiers. Directly constructs AtomSpec / _Model / _Chain / _Residue /
 * _Atom objects without an intermediate AST or external parser generator.
 *
 * Comma-separated lists (model ranges, chains/residues, atoms, attributes)
 * and binary operators (&, |) are parsed iteratively so stack usage is O(1)
 * regardless of list length. Parenthesis/negation nesting is depth-guarded.
 */

#include <cctype>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "Python.h"

namespace {

constexpr int MAX_NESTING_DEPTH = 256;

// RAII wrapper for owned PyObject* references.
class PyRef {
    PyObject* ptr_;
public:
    PyRef() noexcept : ptr_(nullptr) {}
    explicit PyRef(PyObject* p) noexcept : ptr_(p) {}
    PyRef(const PyRef& other) noexcept : ptr_(other.ptr_) { Py_XINCREF(ptr_); }
    PyRef(PyRef&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    ~PyRef() { Py_XDECREF(ptr_); }

    PyRef& operator=(const PyRef& other) noexcept {
        if (this != &other) {
            Py_XINCREF(other.ptr_);
            Py_XDECREF(ptr_);
            ptr_ = other.ptr_;
        }
        return *this;
    }
    PyRef& operator=(PyRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(ptr_);
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    static PyRef borrow(PyObject* p) noexcept {
        Py_XINCREF(p);
        return PyRef(p);
    }

    PyObject* get() const noexcept { return ptr_; }
    PyObject* release() noexcept {
        PyObject* p = ptr_;
        ptr_ = nullptr;
        return p;
    }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }
};

struct ParseFailure : public std::exception {
    size_t byte_pos;
    std::string message;
    ParseFailure(size_t pos, std::string msg) : byte_pos(pos), message(std::move(msg)) {}
    const char* what() const noexcept override { return message.c_str(); }
};

struct SemanticsFailure : public std::exception {
    size_t byte_pos;
    std::string message;
    SemanticsFailure(size_t pos, std::string msg) : byte_pos(pos), message(std::move(msg)) {}
    const char* what() const noexcept override { return message.c_str(); }
};

// Signals that a Python exception is already set via PyErr_*.
struct PythonError : public std::exception {};

// Cached Python callables/constants initialized lazily on first parse().
struct PyCache {
    bool initialized = false;
    bool color_initialized = false;

    PyObject* AtomSpec_class = nullptr;
    PyObject* UserError_class = nullptr;
    PyObject* _Atom_class = nullptr;
    PyObject* _AttrList_class = nullptr;
    PyObject* _AttrTest_class = nullptr;
    PyObject* _Chain_class = nullptr;
    PyObject* _Invert_class = nullptr;
    PyObject* _Model_class = nullptr;
    PyObject* _ModelHierarchy_class = nullptr;
    PyObject* _ModelList_class = nullptr;
    PyObject* _ModelRange_class = nullptr;
    PyObject* _ModelRangeList_class = nullptr;
    PyObject* _Part_class = nullptr;
    PyObject* _PartList_class = nullptr;
    PyObject* _Residue_class = nullptr;
    PyObject* _SelectorName_class = nullptr;
    PyObject* _Term_class = nullptr;
    PyObject* _ZoneSelector_class = nullptr;
    PyObject* get_selector_func = nullptr;

    PyObject* color_converter_func = nullptr;
    PyObject* TinyArray_class = nullptr;

    PyObject* op_eq = nullptr;
    PyObject* op_ge = nullptr;
    PyObject* op_gt = nullptr;
    PyObject* op_le = nullptr;
    PyObject* op_lt = nullptr;
    PyObject* op_ne = nullptr;
    PyObject* op_not = nullptr;
    PyObject* op_truth = nullptr;

    PyObject* add_part_str = nullptr;
    PyObject* uint8x4_str = nullptr;
    PyObject* sym_and = nullptr;
    PyObject* sym_or = nullptr;
    PyObject* str_start = nullptr;
    PyObject* str_end = nullptr;
    PyObject* str_star = nullptr;
    PyObject* str_caret = nullptr;
    PyObject* str_eqeq = nullptr;
    PyObject* str_neqeq = nullptr;
    PyObject* str_ltgt = nullptr;
    PyObject* kwnames_add_implied = nullptr;
};

static PyCache cache;
static PyObject* ParseError_type = nullptr;
static PyObject* SemanticsError_type = nullptr;

static PyObject*
import_attr(const char* mod_name, const char* attr_name)
{
    PyRef mod(PyImport_ImportModule(mod_name));
    if (!mod)
        return nullptr;
    return PyObject_GetAttrString(mod.get(), attr_name);
}

static bool
ensure_cache()
{
    if (cache.initialized)
        return true;

#define LOAD_ATTR(field, mod, attr)                         \
    do {                                                    \
        if (!cache.field) {                                 \
            cache.field = import_attr(mod, attr);           \
            if (!cache.field)                               \
                return false;                               \
        }                                                   \
    } while (0)

#define LOAD_STR(field, lit)                                \
    do {                                                    \
        if (!cache.field) {                                 \
            cache.field = PyUnicode_InternFromString(lit);  \
            if (!cache.field)                               \
                return false;                               \
        }                                                   \
    } while (0)

    const char* as_mod = "chimerax.core.commands.atomspec";
    LOAD_ATTR(AtomSpec_class, as_mod, "AtomSpec");
    LOAD_ATTR(UserError_class, "chimerax.core.errors", "UserError");
    LOAD_ATTR(_Atom_class, as_mod, "_Atom");
    LOAD_ATTR(_AttrList_class, as_mod, "_AttrList");
    LOAD_ATTR(_AttrTest_class, as_mod, "_AttrTest");
    LOAD_ATTR(_Chain_class, as_mod, "_Chain");
    LOAD_ATTR(_Invert_class, as_mod, "_Invert");
    LOAD_ATTR(_Model_class, as_mod, "_Model");
    LOAD_ATTR(_ModelHierarchy_class, as_mod, "_ModelHierarchy");
    LOAD_ATTR(_ModelList_class, as_mod, "_ModelList");
    LOAD_ATTR(_ModelRange_class, as_mod, "_ModelRange");
    LOAD_ATTR(_ModelRangeList_class, as_mod, "_ModelRangeList");
    LOAD_ATTR(_Part_class, as_mod, "_Part");
    LOAD_ATTR(_PartList_class, as_mod, "_PartList");
    LOAD_ATTR(_Residue_class, as_mod, "_Residue");
    LOAD_ATTR(_SelectorName_class, as_mod, "_SelectorName");
    LOAD_ATTR(_Term_class, as_mod, "_Term");
    LOAD_ATTR(_ZoneSelector_class, as_mod, "_ZoneSelector");
    LOAD_ATTR(get_selector_func, as_mod, "get_selector");

    LOAD_ATTR(op_eq, "operator", "eq");
    LOAD_ATTR(op_ge, "operator", "ge");
    LOAD_ATTR(op_gt, "operator", "gt");
    LOAD_ATTR(op_le, "operator", "le");
    LOAD_ATTR(op_lt, "operator", "lt");
    LOAD_ATTR(op_ne, "operator", "ne");
    LOAD_ATTR(op_not, "operator", "not_");
    LOAD_ATTR(op_truth, "operator", "truth");

    LOAD_STR(add_part_str, "add_part");
    LOAD_STR(uint8x4_str, "uint8x4");
    LOAD_STR(sym_and, "&");
    LOAD_STR(sym_or, "|");
    LOAD_STR(str_start, "start");
    LOAD_STR(str_end, "end");
    LOAD_STR(str_star, "*");
    LOAD_STR(str_caret, "^");
    LOAD_STR(str_eqeq, "==");
    LOAD_STR(str_neqeq, "!==");
    LOAD_STR(str_ltgt, "<>");

    if (!cache.kwnames_add_implied) {
        PyRef kw(PyUnicode_InternFromString("add_implied"));
        if (!kw)
            return false;
        PyObject* tup = PyTuple_New(1);
        if (!tup)
            return false;
        PyTuple_SET_ITEM(tup, 0, kw.release());
        cache.kwnames_add_implied = tup;
    }

#undef LOAD_ATTR
#undef LOAD_STR

    cache.initialized = true;
    return true;
}

static bool
ensure_color_cache()
{
    if (cache.color_initialized)
        return true;
    if (!cache.color_converter_func) {
        PyRef ColorArg_class(import_attr("chimerax.core.commands", "ColorArg"));
        if (!ColorArg_class)
            return false;
        PyRef make_converter(import_attr("chimerax.core.commands", "make_converter"));
        if (!make_converter)
            return false;
        cache.color_converter_func = PyObject_CallOneArg(make_converter.get(), ColorArg_class.get());
        if (!cache.color_converter_func)
            return false;
    }
    if (!cache.TinyArray_class) {
        cache.TinyArray_class = import_attr("tinyarray", "array");
        if (!cache.TinyArray_class)
            return false;
    }
    cache.color_initialized = true;
    return true;
}

// Convert UTF-8 byte offset in [s, s + len) to Python Unicode codepoint index.
static Py_ssize_t
byte_offset_to_char_offset(const char* s, size_t byte_pos)
{
    Py_ssize_t chars = 0;
    for (size_t i = 0; i < byte_pos; ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80)
            ++chars;
    }
    return chars;
}

inline bool is_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_alpha(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_hex(unsigned char c) noexcept {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool is_alnum(unsigned char c) noexcept {
    return is_alpha(c) || is_digit(c);
}

inline bool is_ident_start(unsigned char c) noexcept {
    return is_alpha(c) || c == '_';
}

inline bool is_ident_cont(unsigned char c) noexcept {
    return is_alnum(c) || c == '_';
}

inline bool is_selector_cont(unsigned char c) noexcept {
    return is_alnum(c) || c == '_' || c == '-' || c == '+';
}

inline bool is_part_start_char(unsigned char c) noexcept {
    return is_alnum(c) || c == '_' || c == '\'' || c == '"' ||
           c == '*' || c == '?' || c == '[' || c == ']' || c == '\\';
}

inline bool is_part_end_char(unsigned char c) noexcept {
    return is_alnum(c) || c == '-' || c == '_' || c == '\'' || c == '"' || c == '\\';
}

inline bool is_atom_name_char(unsigned char c) noexcept {
    return is_alnum(c) || c == '-' || c == '+' || c == '_' || c == '\'' || c == '"' ||
           c == '*' || c == '?' || c == '[' || c == ']' || c == '\\';
}

inline bool is_unquoted_attr_val_char(unsigned char c) noexcept {
    if (is_ws(c))
        return false;
    switch (c) {
        case ',':
        case '#':
        case '/':
        case ':':
        case '@':
        case ';':
        case '"':
        case '\'':
        case '(':
        case ')':
        case '&':
        case '|':
            return false;
        default:
            return true;
    }
}

inline bool is_zone_prefix_at(const char* s, size_t len, size_t p) noexcept {
    if (p + 1 >= len)
        return false;
    char c0 = s[p];
    char c1 = s[p + 1];
    return (c0 == '@' || c0 == ':' || c0 == '/' || c0 == '#') &&
           (c1 == '>' || c1 == '<');
}

class SpecParser {
    PyObject* session_;
    const char* s_;
    size_t len_;
    size_t pos_;
    bool add_implied_;
    int depth_;

    // Track furthest parse failure for diagnostic error reporting.
    size_t err_pos_;
    std::string err_msg_;
    bool has_err_;

    void record_error(size_t p, const char* msg) {
        if (!has_err_ || p >= err_pos_) {
            err_pos_ = p;
            err_msg_ = msg;
            has_err_ = true;
        }
    }

    size_t skip_ws_from(size_t p) const noexcept {
        while (p < len_) {
            unsigned char c = static_cast<unsigned char>(s_[p]);
            if (is_ws(c)) {
                ++p;
            } else if (c == 0xC2 && p + 1 < len_ &&
                       static_cast<unsigned char>(s_[p + 1]) == 0xA0) {
                // UTF-8 non-breaking space (\u00A0), common when copy-pasting from HTML docs.
                p += 2;
            } else {
                break;
            }
        }
        return p;
    }

    void skip_ws() noexcept {
        pos_ = skip_ws_from(pos_);
    }

    bool peek_str(const char* lit, size_t n) const noexcept {
        return pos_ + n <= len_ && std::memcmp(s_ + pos_, lit, n) == 0;
    }

    PyRef make_str(size_t start, size_t end) {
        PyRef obj(PyUnicode_FromStringAndSize(s_ + start, static_cast<Py_ssize_t>(end - start)));
        if (!obj)
            throw PythonError();
        return obj;
    }

    PyRef call_atomspec(PyObject* op, PyObject* left, PyObject* right) {
        PyObject* args[4] = {
            op, left, right, add_implied_ ? Py_True : Py_False
        };
        PyRef res(PyObject_Vectorcall(cache.AtomSpec_class, args, 3, cache.kwnames_add_implied));
        if (!res)
            throw PythonError();
        return res;
    }

    PyRef call_invert(PyObject* inner) {
        PyObject* args[2] = {
            inner, add_implied_ ? Py_True : Py_False
        };
        PyRef res(PyObject_Vectorcall(cache._Invert_class, args, 1, cache.kwnames_add_implied));
        if (!res)
            throw PythonError();
        return res;
    }

    void add_subpart(PyObject* container, PyObject* part) {
        PyRef r(PyObject_CallMethodOneArg(container, cache.add_part_str, part));
        if (!r)
            throw PythonError();
    }

    // zone_selector = ('@>'|'@<'|':>'|':<'|'/>'|'/<'|'#>'|'#<') real_number
    // real_number   = [0-9]* '.'? [0-9]+
    PyRef try_parse_zone_selector() {
        size_t saved = pos_;
        skip_ws();
        if (!is_zone_prefix_at(s_, len_, pos_)) {
            pos_ = saved;
            return PyRef();
        }
        size_t op_start = pos_;
        pos_ += 2;
        skip_ws();

        // Parse real_number: [0-9]* '.' [0-9]+  |  [0-9]+
        size_t num_start = pos_;
        size_t p = pos_;
        size_t digits_before = 0;
        while (p < len_ && is_digit(static_cast<unsigned char>(s_[p]))) {
            ++p;
            ++digits_before;
        }
        if (p < len_ && s_[p] == '.') {
            size_t p_after_dot = p + 1;
            size_t digits_after = 0;
            while (p_after_dot < len_ && is_digit(static_cast<unsigned char>(s_[p_after_dot]))) {
                ++p_after_dot;
                ++digits_after;
            }
            if (digits_after > 0) {
                p = p_after_dot;
            } else if (digits_before == 0) {
                record_error(pos_, "expected distance after zone operator");
                pos_ = saved;
                return PyRef();
            }
            // Note: if digits_before > 0 and digits_after == 0, leave '.' unconsumed
            // to match /[0-9]*\.?[0-9]+/.
        } else if (digits_before == 0) {
            record_error(pos_, "expected distance after zone operator");
            pos_ = saved;
            return PyRef();
        }
        pos_ = p;

        PyRef op_str = make_str(op_start, op_start + 2);
        PyRef num_str = make_str(num_start, pos_);
        PyRef dist(PyFloat_FromString(num_str.get()));
        if (!dist)
            throw PythonError();
        PyRef zone(PyObject_CallFunctionObjArgs(
            cache._ZoneSelector_class, op_str.get(), dist.get(), nullptr));
        if (!zone)
            throw PythonError();
        return zone;
    }

    // attr_name = [a-zA-Z_][a-zA-Z0-9_]*
    bool parse_attr_name(size_t& start, size_t& end) noexcept {
        if (pos_ >= len_ || !is_ident_start(static_cast<unsigned char>(s_[pos_])))
            return false;
        start = pos_;
        ++pos_;
        while (pos_ < len_ && is_ident_cont(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
        end = pos_;
        return true;
    }

    // attr_operator = '!==' | '>=' | '<=' | '==' | '!=' | '<>' | '>' | '<' | '='
    PyObject* try_parse_attr_operator(std::string& raw_op) {
        if (peek_str("!==", 3)) {
            pos_ += 3;
            raw_op = "!==";
            return cache.str_neqeq;
        }
        if (peek_str(">=", 2)) {
            pos_ += 2;
            raw_op = ">=";
            return cache.op_ge;
        }
        if (peek_str("<=", 2)) {
            pos_ += 2;
            raw_op = "<=";
            return cache.op_le;
        }
        if (peek_str("==", 2)) {
            pos_ += 2;
            raw_op = "==";
            return cache.str_eqeq;
        }
        if (peek_str("!=", 2)) {
            pos_ += 2;
            raw_op = "!=";
            return cache.op_ne;
        }
        if (peek_str("<>", 2)) {
            pos_ += 2;
            raw_op = "<>";
            return cache.str_ltgt;
        }
        if (pos_ < len_) {
            if (s_[pos_] == '>') {
                ++pos_;
                raw_op = ">";
                return cache.op_gt;
            }
            if (s_[pos_] == '<') {
                ++pos_;
                raw_op = "<";
                return cache.op_lt;
            }
            if (s_[pos_] == '=') {
                ++pos_;
                raw_op = "=";
                return cache.op_eq;
            }
        }
        return nullptr;
    }

    // attr_value = '"' [^"]* '"' | "'" [^']* "'" | unquoted+
    PyRef parse_attr_value(size_t name_start, size_t name_end, const std::string& raw_op) {
        skip_ws();
        bool quoted = false;
        size_t val_start = pos_;
        size_t val_end = pos_;

        if (pos_ < len_ && (s_[pos_] == '"' || s_[pos_] == '\'')) {
            char quote = s_[pos_];
            size_t p = pos_ + 1;
            while (p < len_ && s_[p] != quote)
                ++p;
            if (p >= len_) {
                record_error(pos_, "unterminated quoted attribute value");
                return PyRef();
            }
            quoted = true;
            val_start = pos_ + 1;
            val_end = p;
            pos_ = p + 1;
        } else {
            while (pos_ < len_) {
                unsigned char uc = static_cast<unsigned char>(s_[pos_]);
                if (!is_unquoted_attr_val_char(uc))
                    break;
                if (uc == 0xC2 && pos_ + 1 < len_ &&
                    static_cast<unsigned char>(s_[pos_ + 1]) == 0xA0)
                    break;
                ++pos_;
            }
            val_end = pos_;
            if (val_end == val_start) {
                record_error(pos_, "expected attribute value");
                return PyRef();
            }
        }

        // Check if attr_name ends with "color" (ASCII case-insensitive)
        size_t name_len = name_end - name_start;
        bool is_color_attr = false;
        if (name_len >= 5) {
            const char* tail = s_ + name_end - 5;
            is_color_attr =
                (std::tolower(static_cast<unsigned char>(tail[0])) == 'c') &&
                (std::tolower(static_cast<unsigned char>(tail[1])) == 'o') &&
                (std::tolower(static_cast<unsigned char>(tail[2])) == 'l') &&
                (std::tolower(static_cast<unsigned char>(tail[3])) == 'o') &&
                (std::tolower(static_cast<unsigned char>(tail[4])) == 'r');
        }

        PyRef py_str = make_str(val_start, val_end);
        if (is_color_attr) {
            if (!ensure_color_cache())
                throw PythonError();
            PyRef color(PyObject_CallFunctionObjArgs(
                cache.color_converter_func, session_, py_str.get(), nullptr));
            if (!color) {
                if (PyErr_ExceptionMatches(PyExc_ValueError)) {
                    PyRef exc(PyErr_GetRaisedException());
                    PyRef exc_str(exc ? PyObject_Str(exc.get()) : PyUnicode_FromString(""));
                    const char* err_utf8 = exc_str ? PyUnicode_AsUTF8(exc_str.get()) : "";
                    std::string msg = "bad color: ";
                    msg.append(s_ + val_start, val_end - val_start);
                    msg.append(": ");
                    if (err_utf8)
                        msg.append(err_utf8);
                    PyErr_SetString(cache.UserError_class, msg.c_str());
                }
                throw PythonError();
            }
            PyRef color_array(PyObject_CallMethodNoArgs(color.get(), cache.uint8x4_str));
            if (!color_array)
                throw PythonError();
            PyRef ta_val(PyObject_CallOneArg(cache.TinyArray_class, color_array.get()));
            if (!ta_val)
                throw PythonError();
            return ta_val;
        }

        if (quoted || raw_op == "==" || raw_op == "!==")
            return py_str;

        // Convert unquoted value to int, else float, else str.
        PyRef int_val(PyLong_FromUnicodeObject(py_str.get(), 10));
        if (int_val)
            return int_val;
        PyErr_Clear();

        PyRef float_val(PyFloat_FromString(py_str.get()));
        if (float_val)
            return float_val;
        PyErr_Clear();

        return py_str;
    }

    // attr_test = '^' attr_name | attr_name [attr_operator attr_value]
    PyRef parse_attr_test() {
        size_t saved = pos_;
        skip_ws();
        if (pos_ < len_ && s_[pos_] == '^') {
            ++pos_;
            skip_ws();
            size_t ns = 0, ne = 0;
            if (!parse_attr_name(ns, ne)) {
                record_error(pos_, "expected attribute name after '^'");
                pos_ = saved;
                return PyRef();
            }
            PyRef name_obj = make_str(ns, ne);
            PyRef test(PyObject_CallFunctionObjArgs(
                cache._AttrTest_class, cache.str_caret, name_obj.get(),
                cache.op_not, Py_None, nullptr));
            if (!test)
                throw PythonError();
            return test;
        }

        size_t ns = 0, ne = 0;
        if (!parse_attr_name(ns, ne)) {
            pos_ = saved;
            return PyRef();
        }
        size_t after_name = pos_;
        skip_ws();
        std::string raw_op;
        PyObject* op_obj = try_parse_attr_operator(raw_op);
        if (op_obj != nullptr) {
            PyRef val = parse_attr_value(ns, ne, raw_op);
            if (!val) {
                // Backtrack to bare attribute test if operator+value failed?
                // In _atomspec.peg, attr_test = name op value | name, so if
                // value fails after an operator, grako backtracks to bare name.
                pos_ = after_name;
                PyRef name_obj = make_str(ns, ne);
                PyRef test(PyObject_CallFunctionObjArgs(
                    cache._AttrTest_class, Py_None, name_obj.get(),
                    cache.op_truth, Py_None, nullptr));
                if (!test)
                    throw PythonError();
                return test;
            }
            PyRef name_obj = make_str(ns, ne);
            PyRef test(PyObject_CallFunctionObjArgs(
                cache._AttrTest_class, Py_None, name_obj.get(),
                op_obj, val.get(), nullptr));
            if (!test)
                throw PythonError();
            return test;
        }

        pos_ = after_name;
        PyRef name_obj = make_str(ns, ne);
        PyRef test(PyObject_CallFunctionObjArgs(
            cache._AttrTest_class, Py_None, name_obj.get(),
            cache.op_truth, Py_None, nullptr));
        if (!test)
            throw PythonError();
        return test;
    }

    // attribute_list = attr_test (',' attr_test)*
    PyRef parse_attribute_list() {
        size_t saved = pos_;
        PyRef first = parse_attr_test();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef list(PyObject_CallNoArgs(cache._AttrList_class));
        if (!list)
            throw PythonError();
        if (PyList_Append(list.get(), first.get()) < 0)
            throw PythonError();

        while (true) {
            size_t before_comma = pos_;
            skip_ws();
            if (pos_ >= len_ || s_[pos_] != ',') {
                pos_ = before_comma;
                break;
            }
            ++pos_;
            PyRef next = parse_attr_test();
            if (!next) {
                pos_ = before_comma;
                break;
            }
            if (PyList_Append(list.get(), next.get()) < 0)
                throw PythonError();
        }
        return list;
    }

    // atom_name = [-+]?[a-zA-Z0-9_'"*?\[\]\\][-a-zA-Z0-9_+'"*?\[\]\\]*
    // (Allows leading '-' or '+' followed by at least one non-sign char, and interior '-'/'+')
    PyRef parse_atom_name() {
        size_t saved = pos_;
        skip_ws();
        size_t start = pos_;
        if (pos_ < len_ && (s_[pos_] == '-' || s_[pos_] == '+')) {
            if (pos_ + 1 >= len_ || !is_part_start_char(static_cast<unsigned char>(s_[pos_ + 1]))) {
                pos_ = saved;
                return PyRef();
            }
            ++pos_;
        } else if (pos_ >= len_ || !is_part_start_char(static_cast<unsigned char>(s_[pos_]))) {
            pos_ = saved;
            return PyRef();
        }
        while (pos_ < len_ && is_atom_name_char(static_cast<unsigned char>(s_[pos_])))
            ++pos_;

        PyRef name_str = make_str(start, pos_);
        PyRef part(PyObject_CallFunctionObjArgs(
            cache._Part_class, name_str.get(), Py_None, nullptr));
        if (!part)
            throw PythonError();
        return part;
    }

    // atom_list = atom_name (',' atom_name)*   [iterative, O(N) time, O(1) stack]
    PyRef parse_atom_list() {
        size_t saved = pos_;
        PyRef first = parse_atom_name();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef list(PyObject_CallOneArg(cache._PartList_class, first.get()));
        if (!list)
            throw PythonError();

        while (true) {
            size_t before_comma = pos_;
            skip_ws();
            if (pos_ >= len_ || s_[pos_] != ',') {
                pos_ = before_comma;
                break;
            }
            ++pos_;
            PyRef next = parse_atom_name();
            if (!next) {
                pos_ = before_comma;
                break;
            }
            if (PyList_Append(list.get(), next.get()) < 0)
                throw PythonError();
        }
        return list;
    }

    // atom = '@@' attribute_list | '@' atom_list ['@@' attribute_list]
    PyRef parse_atom() {
        size_t saved = pos_;
        skip_ws();
        if (peek_str("@@", 2)) {
            pos_ += 2;
            PyRef attrs = parse_attribute_list();
            if (!attrs) {
                record_error(pos_, "expected attribute list after '@@'");
                pos_ = saved;
                return PyRef();
            }
            PyRef atom(PyObject_CallFunctionObjArgs(
                cache._Atom_class, Py_None, attrs.get(), nullptr));
            if (!atom)
                throw PythonError();
            return atom;
        }
        if (pos_ >= len_ || s_[pos_] != '@' || is_zone_prefix_at(s_, len_, pos_)) {
            pos_ = saved;
            return PyRef();
        }
        ++pos_;
        PyRef parts = parse_atom_list();
        if (!parts) {
            record_error(pos_, "expected atom name after '@'");
            pos_ = saved;
            return PyRef();
        }
        PyRef attrs = PyRef::borrow(Py_None);
        size_t before_attr = pos_;
        skip_ws();
        if (peek_str("@@", 2)) {
            pos_ += 2;
            PyRef parsed_attrs = parse_attribute_list();
            if (parsed_attrs) {
                attrs = std::move(parsed_attrs);
            } else {
                pos_ = before_attr;
            }
        } else {
            pos_ = before_attr;
        }
        PyRef atom(PyObject_CallFunctionObjArgs(
            cache._Atom_class, parts.get(), attrs.get(), nullptr));
        if (!atom)
            throw PythonError();
        return atom;
    }

    // part_range_list = -?[a-zA-Z0-9_'"*?\[\]\\]+ [ '-' [-a-zA-Z0-9_'"\\]+ ]
    PyRef parse_part_range() {
        size_t saved = pos_;
        skip_ws();
        size_t start_begin = pos_;
        if (pos_ < len_ && s_[pos_] == '-') {
            if (pos_ + 1 >= len_ || !is_part_start_char(static_cast<unsigned char>(s_[pos_ + 1]))) {
                pos_ = saved;
                return PyRef();
            }
            ++pos_;
        } else if (pos_ >= len_ || !is_part_start_char(static_cast<unsigned char>(s_[pos_]))) {
            pos_ = saved;
            return PyRef();
        }
        while (pos_ < len_ && is_part_start_char(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
        size_t start_end = pos_;

        PyRef start_str = make_str(start_begin, start_end);
        PyRef end_obj = PyRef::borrow(Py_None);

        // No whitespace allowed around '-' so trailing negative numbers like
        // ":1 -10" are not swallowed as a residue range.
        size_t after_start = pos_;
        if (pos_ < len_ && s_[pos_] == '-') {
            ++pos_;
            size_t end_begin = pos_;
            while (pos_ < len_ && is_part_end_char(static_cast<unsigned char>(s_[pos_])))
                ++pos_;
            if (pos_ > end_begin) {
                end_obj = make_str(end_begin, pos_);
            } else {
                pos_ = after_start;
            }
        }

        PyRef part(PyObject_CallFunctionObjArgs(
            cache._Part_class, start_str.get(), end_obj.get(), nullptr));
        if (!part)
            throw PythonError();
        return part;
    }

    // part_list = part_range (',' part_range)*   [iterative, O(N) time, O(1) stack]
    PyRef parse_part_list() {
        size_t saved = pos_;
        PyRef first = parse_part_range();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef list(PyObject_CallOneArg(cache._PartList_class, first.get()));
        if (!list)
            throw PythonError();

        while (true) {
            size_t before_comma = pos_;
            skip_ws();
            if (pos_ >= len_ || s_[pos_] != ',') {
                pos_ = before_comma;
                break;
            }
            ++pos_;
            PyRef next = parse_part_range();
            if (!next) {
                pos_ = before_comma;
                break;
            }
            if (PyList_Append(list.get(), next.get()) < 0)
                throw PythonError();
        }
        return list;
    }

    // residue = '::' attribute_list atom*
    //         | ':' part_list ['::' attribute_list] atom*
    //         | atom+
    PyRef parse_residue() {
        size_t saved = pos_;
        skip_ws();
        if (peek_str("::", 2)) {
            pos_ += 2;
            PyRef attrs = parse_attribute_list();
            if (!attrs) {
                record_error(pos_, "expected attribute list after '::'");
                pos_ = saved;
                return PyRef();
            }
            PyRef res(PyObject_CallFunctionObjArgs(
                cache._Residue_class, Py_None, attrs.get(), nullptr));
            if (!res)
                throw PythonError();
            while (PyRef atom = parse_atom())
                add_subpart(res.get(), atom.get());
            return res;
        }
        if (pos_ < len_ && s_[pos_] == ':' && !is_zone_prefix_at(s_, len_, pos_)) {
            ++pos_;
            PyRef parts = parse_part_list();
            if (!parts) {
                record_error(pos_, "expected residue specifier after ':'");
                pos_ = saved;
                return PyRef();
            }
            PyRef attrs = PyRef::borrow(Py_None);
            size_t before_attr = pos_;
            skip_ws();
            if (peek_str("::", 2)) {
                pos_ += 2;
                PyRef parsed_attrs = parse_attribute_list();
                if (parsed_attrs) {
                    attrs = std::move(parsed_attrs);
                } else {
                    pos_ = before_attr;
                }
            } else {
                pos_ = before_attr;
            }
            PyRef res(PyObject_CallFunctionObjArgs(
                cache._Residue_class, parts.get(), attrs.get(), nullptr));
            if (!res)
                throw PythonError();
            while (PyRef atom = parse_atom())
                add_subpart(res.get(), atom.get());
            return res;
        }

        // atom+
        pos_ = saved;
        PyRef first_atom = parse_atom();
        if (!first_atom) {
            pos_ = saved;
            return PyRef();
        }
        PyRef res(PyObject_CallFunctionObjArgs(
            cache._Residue_class, Py_None, Py_None, nullptr));
        if (!res)
            throw PythonError();
        add_subpart(res.get(), first_atom.get());
        while (PyRef atom = parse_atom())
            add_subpart(res.get(), atom.get());
        return res;
    }

    // chain = '//' attribute_list residue*
    //       | '/' part_list ['//' attribute_list] residue*
    //       | residue+
    PyRef parse_chain() {
        size_t saved = pos_;
        skip_ws();
        if (peek_str("//", 2)) {
            pos_ += 2;
            PyRef attrs = parse_attribute_list();
            if (!attrs) {
                record_error(pos_, "expected attribute list after '//'");
                pos_ = saved;
                return PyRef();
            }
            PyRef chain(PyObject_CallFunctionObjArgs(
                cache._Chain_class, Py_None, attrs.get(), nullptr));
            if (!chain)
                throw PythonError();
            while (PyRef res = parse_residue())
                add_subpart(chain.get(), res.get());
            return chain;
        }
        if (pos_ < len_ && s_[pos_] == '/' && !is_zone_prefix_at(s_, len_, pos_)) {
            ++pos_;
            PyRef parts = parse_part_list();
            if (!parts) {
                record_error(pos_, "expected chain specifier after '/'");
                pos_ = saved;
                return PyRef();
            }
            PyRef attrs = PyRef::borrow(Py_None);
            size_t before_attr = pos_;
            skip_ws();
            if (peek_str("//", 2)) {
                pos_ += 2;
                PyRef parsed_attrs = parse_attribute_list();
                if (parsed_attrs) {
                    attrs = std::move(parsed_attrs);
                } else {
                    pos_ = before_attr;
                }
            } else {
                pos_ = before_attr;
            }
            PyRef chain(PyObject_CallFunctionObjArgs(
                cache._Chain_class, parts.get(), attrs.get(), nullptr));
            if (!chain)
                throw PythonError();
            while (PyRef res = parse_residue())
                add_subpart(chain.get(), res.get());
            return chain;
        }

        // residue+
        pos_ = saved;
        PyRef first_res = parse_residue();
        if (!first_res) {
            pos_ = saved;
            return PyRef();
        }
        PyRef chain(PyObject_CallFunctionObjArgs(
            cache._Chain_class, Py_None, Py_None, nullptr));
        if (!chain)
            throw PythonError();
        add_subpart(chain.get(), first_res.get());
        while (PyRef res = parse_residue())
            add_subpart(chain.get(), res.get());
        return chain;
    }

    // model_spec = [0-9]{1,5}(?![0-9A-Fa-f])
    PyRef try_parse_model_spec_number() {
        size_t p = pos_;
        long val = 0;
        size_t count = 0;
        while (p < len_ && count < 5 && is_digit(static_cast<unsigned char>(s_[p]))) {
            val = val * 10 + (s_[p] - '0');
            ++p;
            ++count;
        }
        if (count == 0)
            return PyRef();
        if (p < len_ && is_hex(static_cast<unsigned char>(s_[p])))
            return PyRef();
        pos_ = p;
        PyRef num(PyLong_FromLong(val));
        if (!num)
            throw PythonError();
        return num;
    }

    PyRef try_parse_model_spec_start(bool& is_start_word) {
        is_start_word = false;
        skip_ws();
        if (PyRef num = try_parse_model_spec_number())
            return num;
        if (peek_str("start", 5)) {
            pos_ += 5;
            is_start_word = true;
            return PyRef::borrow(cache.str_start);
        }
        if (pos_ < len_ && s_[pos_] == '*') {
            ++pos_;
            return PyRef::borrow(cache.str_star);
        }
        return PyRef();
    }

    PyRef try_parse_model_spec_end() {
        skip_ws();
        if (PyRef num = try_parse_model_spec_number())
            return num;
        if (peek_str("end", 3)) {
            pos_ += 3;
            return PyRef::borrow(cache.str_end);
        }
        if (pos_ < len_ && s_[pos_] == '*') {
            ++pos_;
            return PyRef::borrow(cache.str_star);
        }
        return PyRef();
    }

    // model_range = model_spec_start '-' model_spec_end | model_spec_any
    PyRef parse_model_range() {
        size_t saved = pos_;
        bool is_start_word = false;
        PyRef start = try_parse_model_spec_start(is_start_word);
        if (!start) {
            pos_ = saved;
            return PyRef();
        }
        // No whitespace allowed before '-' so trailing negative numbers like
        // "#1 -5" are not swallowed as a model range.
        size_t after_start = pos_;
        if (pos_ < len_ && s_[pos_] == '-') {
            ++pos_;
            PyRef end = try_parse_model_spec_end();
            if (end) {
                PyRef mr(PyObject_CallFunctionObjArgs(
                    cache._ModelRange_class, start.get(), end.get(), nullptr));
                if (!mr)
                    throw PythonError();
                return mr;
            }
        }
        if (is_start_word) {
            // "start" is only valid as the left side of a range
            pos_ = saved;
            return PyRef();
        }
        pos_ = after_start;
        PyRef mr(PyObject_CallFunctionObjArgs(
            cache._ModelRange_class, start.get(), Py_None, nullptr));
        if (!mr)
            throw PythonError();
        return mr;
    }

    // model_range_list = model_range (',' model_range)*
    PyRef parse_model_range_list() {
        size_t saved = pos_;
        PyRef first = parse_model_range();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef mrl(PyObject_CallOneArg(cache._ModelRangeList_class, first.get()));
        if (!mrl)
            throw PythonError();

        while (true) {
            size_t before_comma = pos_;
            skip_ws();
            if (pos_ >= len_ || s_[pos_] != ',') {
                pos_ = before_comma;
                break;
            }
            ++pos_;
            PyRef next = parse_model_range();
            if (!next) {
                pos_ = before_comma;
                break;
            }
            if (PyList_Append(mrl.get(), next.get()) < 0)
                throw PythonError();
        }
        return mrl;
    }

    // model_hierarchy = model_range_list ( (?<!\s)'.' model_range_list )*
    PyRef parse_model_hierarchy() {
        size_t saved = pos_;
        PyRef first = parse_model_range_list();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef hierarchy(PyObject_CallOneArg(cache._ModelHierarchy_class, first.get()));
        if (!hierarchy)
            throw PythonError();

        while (pos_ < len_ && s_[pos_] == '.') {
            // Do NOT skip whitespace before '.' (matches /(?<!\s)\./)
            size_t before_dot = pos_;
            ++pos_;
            PyRef next = parse_model_range_list();
            if (!next) {
                pos_ = before_dot;
                break;
            }
            if (PyList_Append(hierarchy.get(), next.get()) < 0)
                throw PythonError();
        }
        return hierarchy;
    }

    // model = ('#!'|'#') model_hierarchy ['##' attribute_list] [model_parts] [zone]
    //       | '##' attribute_list [model_parts] [zone]
    //       | model_parts [zone]
    PyRef parse_model() {
        size_t saved = pos_;
        skip_ws();
        if (pos_ >= len_) {
            pos_ = saved;
            return PyRef();
        }

        bool exact_match = false;
        PyRef hierarchy = PyRef::borrow(Py_None);
        PyRef attrs = PyRef::borrow(Py_None);
        std::vector<PyRef> chains;

        if (peek_str("##", 2)) {
            pos_ += 2;
            attrs = parse_attribute_list();
            if (!attrs) {
                record_error(pos_, "expected attribute list after '##'");
                pos_ = saved;
                return PyRef();
            }
            while (PyRef ch = parse_chain())
                chains.push_back(std::move(ch));
        } else if (s_[pos_] == '#' && !is_zone_prefix_at(s_, len_, pos_)) {
            if (peek_str("#!", 2)) {
                exact_match = true;
                pos_ += 2;
            } else {
                ++pos_;
            }
            hierarchy = parse_model_hierarchy();
            if (!hierarchy) {
                record_error(pos_, "expected model number after '#'");
                pos_ = saved;
                return PyRef();
            }
            size_t before_attr = pos_;
            skip_ws();
            if (peek_str("##", 2)) {
                pos_ += 2;
                PyRef parsed_attrs = parse_attribute_list();
                if (parsed_attrs) {
                    attrs = std::move(parsed_attrs);
                } else {
                    pos_ = before_attr;
                }
            } else {
                pos_ = before_attr;
            }
            while (PyRef ch = parse_chain())
                chains.push_back(std::move(ch));
        } else {
            // model_parts = chain+
            pos_ = saved;
            PyRef first_chain = parse_chain();
            if (!first_chain) {
                pos_ = saved;
                return PyRef();
            }
            chains.push_back(std::move(first_chain));
            while (PyRef ch = parse_chain())
                chains.push_back(std::move(ch));
        }

        PyRef model(PyObject_CallFunctionObjArgs(
            cache._Model_class, exact_match ? Py_True : Py_False,
            hierarchy.get(), attrs.get(), nullptr));
        if (!model)
            throw PythonError();
        for (const auto& ch : chains)
            add_subpart(model.get(), ch.get());

        if (PyRef zone = try_parse_zone_selector()) {
            if (PyObject_SetAttrString(zone.get(), "model", model.get()) < 0)
                throw PythonError();
            return zone;
        }
        return model;
    }

    // model_list = model+
    PyRef parse_model_list() {
        size_t saved = pos_;
        PyRef first = parse_model();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }
        PyRef ml(PyObject_CallNoArgs(cache._ModelList_class));
        if (!ml)
            throw PythonError();
        if (PyList_Append(ml.get(), first.get()) < 0)
            throw PythonError();

        while (PyRef next = parse_model()) {
            if (PyList_Append(ml.get(), next.get()) < 0)
                throw PythonError();
        }
        return ml;
    }

    // selector_name = [a-zA-Z_][-+a-zA-Z0-9_]*
    PyRef parse_selector_name() {
        size_t start = pos_;
        ++pos_;
        while (pos_ < len_ && is_selector_cont(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
        PyRef name = make_str(start, pos_);
        PyRef found(PyObject_CallOneArg(cache.get_selector_func, name.get()));
        if (!found)
            throw PythonError();
        if (found.get() == Py_None) {
            std::string msg = "\"";
            msg.append(s_ + start, pos_ - start);
            msg.append("\" is not a selector name");
            throw SemanticsFailure(start, std::move(msg));
        }
        PyRef sn(PyObject_CallOneArg(cache._SelectorName_class, name.get()));
        if (!sn)
            throw PythonError();
        return sn;
    }

    // as_term = '(' atom_specifier ')' [zone]
    //         | '~' as_term [zone]
    //         | selector_name [zone]
    //         | model_list
    PyRef parse_as_term() {
        size_t saved = pos_;
        skip_ws();
        if (pos_ >= len_) {
            record_error(pos_, "unexpected end of atom specifier");
            pos_ = saved;
            return PyRef();
        }

        unsigned char c = static_cast<unsigned char>(s_[pos_]);
        if (c == '(') {
            if (depth_ >= MAX_NESTING_DEPTH)
                throw ParseFailure(pos_, "atom specifier nesting too deep");
            ++pos_;
            ++depth_;
            PyRef inner;
            try {
                inner = parse_atom_specifier();
            } catch (...) {
                --depth_;
                throw;
            }
            --depth_;
            if (!inner) {
                pos_ = saved;
                return PyRef();
            }
            skip_ws();
            if (pos_ >= len_ || s_[pos_] != ')') {
                record_error(pos_, "expected ')'");
                pos_ = saved;
                return PyRef();
            }
            ++pos_;
            if (PyRef zone = try_parse_zone_selector()) {
                if (PyObject_SetAttrString(zone.get(), "model", inner.get()) < 0)
                    throw PythonError();
                PyRef term(PyObject_CallOneArg(cache._Term_class, zone.get()));
                if (!term)
                    throw PythonError();
                return term;
            }
            return inner;
        }

        if (c == '~') {
            if (depth_ >= MAX_NESTING_DEPTH)
                throw ParseFailure(pos_, "atom specifier nesting too deep");
            ++pos_;
            ++depth_;
            PyRef inner;
            try {
                inner = parse_as_term();
            } catch (...) {
                --depth_;
                throw;
            }
            --depth_;
            if (!inner) {
                pos_ = saved;
                return PyRef();
            }
            PyRef inv = call_invert(inner.get());
            if (PyRef zone = try_parse_zone_selector()) {
                if (PyObject_SetAttrString(zone.get(), "model", inv.get()) < 0)
                    throw PythonError();
                PyRef term(PyObject_CallOneArg(cache._Term_class, zone.get()));
                if (!term)
                    throw PythonError();
                return term;
            }
            return inv;
        }

        if (is_ident_start(c)) {
            PyRef sel = parse_selector_name();
            if (PyRef zone = try_parse_zone_selector()) {
                if (PyObject_SetAttrString(zone.get(), "model", sel.get()) < 0)
                    throw PythonError();
                PyRef term(PyObject_CallOneArg(cache._Term_class, zone.get()));
                if (!term)
                    throw PythonError();
                return term;
            }
            PyRef term(PyObject_CallOneArg(cache._Term_class, sel.get()));
            if (!term)
                throw PythonError();
            return term;
        }

        pos_ = saved;
        PyRef ml = parse_model_list();
        if (!ml) {
            record_error(skip_ws_from(saved), "expected atom specifier");
            pos_ = saved;
            return PyRef();
        }
        PyRef term(PyObject_CallOneArg(cache._Term_class, ml.get()));
        if (!term)
            throw PythonError();
        return term;
    }

    // atom_specifier = as_term ( ('&'|'|') as_term )*
    // Parsed iteratively (O(1) stack) and folded right-to-left to preserve the
    // exact right-associative AST shape of _atomspec.peg.
    PyRef parse_atom_specifier() {
        size_t saved = pos_;
        PyRef first = parse_as_term();
        if (!first) {
            pos_ = saved;
            return PyRef();
        }

        std::vector<PyRef> terms;
        std::vector<PyObject*> ops;
        terms.push_back(std::move(first));

        while (true) {
            size_t before_op = pos_;
            skip_ws();
            if (pos_ >= len_ || (s_[pos_] != '&' && s_[pos_] != '|')) {
                pos_ = before_op;
                break;
            }
            PyObject* op = (s_[pos_] == '&') ? cache.sym_and : cache.sym_or;
            ++pos_;
            PyRef rhs;
            try {
                rhs = parse_as_term();
            } catch (const SemanticsFailure&) {
                // Match grako backtracking: if RHS after &/| is not a valid term,
                // leave the operator unconsumed so the caller sees the prefix match.
                pos_ = before_op;
                break;
            }
            if (!rhs) {
                pos_ = before_op;
                break;
            }
            ops.push_back(op);
            terms.push_back(std::move(rhs));
        }

        // Fold right-to-left:
        // [t0]           -> AtomSpec(None, t0, None)
        // [t0, t1], [&]  -> AtomSpec('&', t0, AtomSpec(None, t1, None))
        PyRef spec = call_atomspec(Py_None, terms.back().get(), Py_None);
        for (size_t i = ops.size(); i > 0; --i) {
            spec = call_atomspec(ops[i - 1], terms[i - 1].get(), spec.get());
        }
        return spec;
    }

public:
    SpecParser(PyObject* session, const char* s, size_t len, bool add_implied)
        : session_(session), s_(s), len_(len), pos_(0),
          add_implied_(add_implied), depth_(0),
          err_pos_(0), has_err_(false) {}

    PyRef run(Py_ssize_t& end_char_pos) {
        PyRef spec = parse_atom_specifier();
        if (!spec) {
            size_t ep = has_err_ ? err_pos_ : pos_;
            std::string msg = has_err_ ? err_msg_ : "no available options";
            throw ParseFailure(ep, std::move(msg));
        }
        end_char_pos = byte_offset_to_char_offset(s_, pos_);
        return spec;
    }
};

static void
set_tuple_error(PyObject* err_type, const char* s, size_t byte_pos, const std::string& msg)
{
    Py_ssize_t char_pos = byte_offset_to_char_offset(s, byte_pos);
    PyRef tup(Py_BuildValue("(ns)", char_pos, msg.c_str()));
    if (!tup)
        return;
    PyErr_SetObject(err_type, tup.get());
}

static const char* docstr_parse =
    "parse(session, text, add_implied=True)\n\n"
    "Parse the leading atom specifier in text and return (AtomSpec, endpos).";

extern "C" PyObject*
spec_parse(PyObject*, PyObject* args, PyObject* kwds)
{
    static char* kwlist[] = {
        const_cast<char*>("session"),
        const_cast<char*>("text"),
        const_cast<char*>("add_implied"),
        nullptr
    };
    PyObject* session = nullptr;
    PyObject* text_obj = nullptr;
    int add_implied = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OUp", kwlist,
                                     &session, &text_obj, &add_implied))
        return nullptr;

    if (!ensure_cache())
        return nullptr;

    Py_ssize_t utf8_len = 0;
    const char* utf8 = PyUnicode_AsUTF8AndSize(text_obj, &utf8_len);
    if (utf8 == nullptr)
        return nullptr;

    try {
        SpecParser parser(session, utf8, static_cast<size_t>(utf8_len), add_implied != 0);
        Py_ssize_t endpos = 0;
        PyRef spec = parser.run(endpos);
        PyRef py_end(PyLong_FromSsize_t(endpos));
        if (!py_end)
            return nullptr;
        PyObject* result = PyTuple_New(2);
        if (!result)
            return nullptr;
        PyTuple_SET_ITEM(result, 0, spec.release());
        PyTuple_SET_ITEM(result, 1, py_end.release());
        return result;
    } catch (const ParseFailure& e) {
        set_tuple_error(ParseError_type, utf8, e.byte_pos, e.message);
        return nullptr;
    } catch (const SemanticsFailure& e) {
        set_tuple_error(SemanticsError_type, utf8, e.byte_pos, e.message);
        return nullptr;
    } catch (const PythonError&) {
        return nullptr;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static PyMethodDef spec_parser_functions[] = {
    { "parse", reinterpret_cast<PyCFunction>(reinterpret_cast<void(*)()>(spec_parse)),
      METH_VARARGS | METH_KEYWORDS, docstr_parse },
    { nullptr, nullptr, 0, nullptr }
};

static PyModuleDef spec_parser_def = {
    PyModuleDef_HEAD_INIT,
    "_spec_parser",
    "Fast recursive-descent parser for ChimeraX atom specifiers",
    -1,
    spec_parser_functions,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // anonymous namespace

PyMODINIT_FUNC
PyInit__spec_parser(void)
{
    PyRef mod(PyModule_Create(&spec_parser_def));
    if (!mod)
        return nullptr;

    if (!ParseError_type) {
        ParseError_type = PyErr_NewException(
            "chimerax.core._spec_parser.ParseError", PyExc_ValueError, nullptr);
        if (!ParseError_type)
            return nullptr;
    }
    if (!SemanticsError_type) {
        SemanticsError_type = PyErr_NewException(
            "chimerax.core._spec_parser.SemanticsError", PyExc_ValueError, nullptr);
        if (!SemanticsError_type)
            return nullptr;
    }

    Py_INCREF(ParseError_type);
    if (PyModule_AddObject(mod.get(), "ParseError", ParseError_type) < 0) {
        Py_DECREF(ParseError_type);
        return nullptr;
    }
    Py_INCREF(SemanticsError_type);
    if (PyModule_AddObject(mod.get(), "SemanticsError", SemanticsError_type) < 0) {
        Py_DECREF(SemanticsError_type);
        return nullptr;
    }

    return mod.release();
}

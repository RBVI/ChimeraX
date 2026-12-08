import gc
import operator
import sys

import pytest

from chimerax.core.commands.atomspec import AtomSpecArg
from chimerax.core.commands.cli import AnnotationError
from chimerax.core.errors import UserError


@pytest.mark.parametrize(
    ("text", "expected_used", "expected_rest", "expected_str"),
    [
        ("#1", "#1", "", "#1"),
        ("#!1", "#!1", "", "#1"),
        ("#1.2.3", "#1.2.3", "", "#1.2.3"),
        ("#1,2,3", "#1,2,3", "", "#1,2,3"),
        ("#1-5", "#1-5", "", "#1-5"),
        ("#start-5", "#start-5", "", "#start-5"),
        ("#1-end", "#1-end", "", "#1-end"),
        ("#*", "#*", "", "#*"),
        ("#1-2.3,4-end", "#1-2.3,4-end", "", "#1-2.3,4-end"),
        ("#1 #2", "#1 #2", "", "#1#2"),
        ("#1.2 .3", "#1.2", " .3", "#1.2"),
        ("/A", "/A", "", "/A"),
        ("/A,B", "/A,B", "", "/A,B"),
        ("/A-C", "/A-C", "", "/A-C"),
        (":10", ":10", "", ":10"),
        (":-10--5", ":-10--5", "", ":-10--5"),
        ("#1 -5", "#1", " -5", "#1"),
        (":1 -10", ":1", " -10", ":1"),
        ("#1:gtp \xa0:< \xa010.5", "#1:gtp \xa0:< \xa010.5", "", "#1:gtp :<10.500"),
        (":10-20A", ":10-20A", "", ":10-20A"),
        (":ALA,GLY,VAL", ":ALA,GLY,VAL", "", ":ALA,GLY,VAL"),
        ("@CA,N,C,O", "@CA,N,C,O", "", "@CA,N,C,O"),
        ("@O5',C1*,CA2+,O1-", "@O5',C1*,CA2+,O1-", "", "@O5',C1*,CA2+,O1-"),
        ("#1/A:10@CA stick", "#1/A:10@CA", " stick", "#1/A:10@CA"),
        ("#1; color red", "#1", "; color red", "#1"),
        (":ALA@CA :GLY@O", ":ALA@CA :GLY@O", "", ":ALA@CA:GLY@O"),
        ('##name="2gbp map 5"', '##name="2gbp map 5"', "", None),
        ('::name="α-helix" red', '::name="α-helix"', " red", None),
        ("#1 @<5", "#1 @<5", "", None),
        ("#1 @>3.5", "#1 @>3.5", "", None),
        ("#1 :<0", "#1 :<0", "", None),
        ("#1 :>.5", "#1 :>.5", "", None),
        ("/A />10", "/A />10", "", None),
        ("~#1 @<5", "~#1 @<5", "", None),
        ('"#1 & #2" red', '"#1 & #2" ', " red", "#1 & #2"),
    ],
)
def test_atomspec_parse_basic(text, expected_used, expected_rest, expected_str):
    ast, used, rest = AtomSpecArg.parse(text, None)
    assert used == expected_used
    assert rest == expected_rest
    if expected_str is not None:
        assert str(ast) == expected_str


@pytest.mark.parametrize("hex_color", ["#ff0000", "#123456", "#12ab", "#1a"])
def test_hex_colors_not_parsed_as_models(hex_color):
    with pytest.raises(AnnotationError):
        AtomSpecArg.parse(hex_color, None)


def test_exact_match_and_add_implied():
    ast, _, _ = AtomSpecArg.parse("#!1.2", None)
    assert ast._left_spec._specifier[0].exact_match is True

    ast, used, rest = AtomSpecArg.parse("=#1/A red", None)
    assert used == "=#1/A"
    assert rest == " red"
    assert ast._add_implied is False

    ast, used, rest = AtomSpecArg.parse('"=#1" red', None)
    assert used == '"=#1" '
    assert rest == " red"
    assert ast._add_implied is False


def test_attributes_and_types():
    ast, _, _ = AtomSpecArg.parse("@@display,^alt_loc,bfactor=-1.5,serial_number>=10", None)
    attrs = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].sub_parts[0].my_attrs
    assert [(a.name, a.op, a.value) for a in attrs] == [
        ("display", operator.truth, None),
        ("alt_loc", operator.not_, None),
        ("bfactor", operator.eq, -1.5),
        ("serial_number", operator.ge, 10),
    ]

    ast, _, _ = AtomSpecArg.parse('::name="276"', None)
    at = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].my_attrs[0]
    assert at.value == "276" and isinstance(at.value, str)

    ast, _, _ = AtomSpecArg.parse('::name=""', None)
    at = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].my_attrs[0]
    assert at.value == "" and isinstance(at.value, str)

    ast, _, _ = AtomSpecArg.parse("::name==123", None)
    at = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].my_attrs[0]
    assert at.op == "==" and at.value == "123" and isinstance(at.value, str)


def test_color_attribute(test_production_session):
    ast, _, _ = AtomSpecArg.parse("@@color=red", test_production_session)
    at = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].sub_parts[0].my_attrs[0]
    assert tuple(at.value) == (255, 0, 0, 255)

    with pytest.raises(UserError, match="bad color"):
        AtomSpecArg.parse("@@color=not_a_real_color", test_production_session)


def test_selectors_and_errors(test_production_session):
    ast, used, rest = AtomSpecArg.parse(
        "(protein|nucleic|solvent) & @@draw_mode=0 stick", test_production_session
    )
    assert used == "(protein|nucleic|solvent) & @@draw_mode=0"
    assert rest == " stick"

    with pytest.raises(AnnotationError, match="not a selector name"):
        AtomSpecArg.parse("definitely_not_a_selector", test_production_session)

    with pytest.raises(AnnotationError, match="mangled"):
        AtomSpecArg.parse('"#1 bogus"', test_production_session)


def test_right_associativity():
    ast, _, _ = AtomSpecArg.parse("#1 & #2 | #3", None)
    assert ast._operator == "&"
    assert ast._right_spec._operator == "|"
    assert str(ast) == "#1 & #2 | #3"


def test_deep_nesting_guard():
    with pytest.raises(AnnotationError, match="nesting"):
        AtomSpecArg.parse("(" * 500 + "#1" + ")" * 500, None)


def test_large_comma_list_and_long_union():
    big_list = ":" + ",".join(str(i) for i in range(1, 20001))
    ast, used, rest = AtomSpecArg.parse(big_list, None)
    assert used == big_list and rest == ""
    parts = ast._left_spec._specifier[0].sub_parts[0].sub_parts[0].my_parts
    assert len(parts) == 20000
    assert parts[0].start == "1"
    assert parts[-1].start == "20000"

    big_chain = " | ".join(f"#{i}" for i in range(1, 2501))
    ast, used, rest = AtomSpecArg.parse(big_chain, None)
    assert used == big_chain and rest == ""
    assert str(ast) == big_chain


def test_long_union_and_mixed_evaluate(test_production_session):
    # Verify iterative evaluation handles chains well past Python's recursion limit
    # without RecursionError and preserves right-associative &/| semantics.
    big_chain = " | ".join(f"@@serial_number={i}" for i in range(1, 2501))
    ast, used, rest = AtomSpecArg.parse(big_chain, test_production_session)
    assert used == big_chain and rest == ""
    assert str(ast) == big_chain
    objs = ast.evaluate(test_production_session)
    assert objs.num_atoms == 0

    # Mixed & / | chain with no recursion errors
    mixed = " & ".join(f"(#{i} | #{i + 1})" for i in range(1, 50))
    ast_m, used_m, rest_m = AtomSpecArg.parse(mixed, test_production_session)
    assert used_m == mixed and rest_m == ""
    assert ast_m.evaluate(test_production_session).num_atoms == 0


def test_no_reference_leaks():
    specs = [
        "#1/A:10-20,30@CA,N,C,O@@bfactor>=20,^alt_loc @<5 red",
        '~#2##name="foo bar" & :ALA::name==ALA',
    ]
    for s in specs:
        AtomSpecArg.parse(s, None)
    gc.collect()
    objs_before = len(gc.get_objects())
    none_before = sys.getrefcount(None)
    for _ in range(500):
        for s in specs:
            AtomSpecArg.parse(s, None)
        try:
            AtomSpecArg.parse("#ff0000", None)
        except AnnotationError:
            pass
    gc.collect()
    objs_after = len(gc.get_objects())
    none_after = sys.getrefcount(None)
    assert objs_after == objs_before
    assert none_after == none_before

import ast

from src.week3_ast_rag.parser import (
    DEFAULT_CODE_DIR,
    parse_code_to_nodes,
    summarize_node_hierarchy,
)


def definitions(source: str) -> set[tuple[str, int, int]]:
    """(scope path, first line, last line) of every class and function, from Python itself."""
    found = set()

    def walk(node, scope):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                path = [*scope, child.name]
                found.add((".".join(path), child.lineno, child.end_lineno))
                walk(child, path)
            else:
                walk(child, scope)

    walk(ast.parse(source), [])
    return found


def chunks(nodes, name):
    return {
        (n.metadata["scope_path"], n.metadata["start_line"], n.metadata["end_line"])
        for n in nodes
        if n.metadata["file_path"] == name and n.metadata["scope_path"]
    }


def test_every_class_and_function_is_a_chunk_with_its_exact_lines():
    nodes = parse_code_to_nodes()
    for name in ("connection.py", "utils.py"):
        assert chunks(nodes, name) == definitions((DEFAULT_CODE_DIR / name).read_text())


def test_line_numbers_are_right_after_accents_and_emoji(tmp_path):
    source = (
        '"""Café \U0001f680 naïve."""\n\n\n'
        'def first():\n    return "é"\n\n\n'
        "def second():\n    return 2\n"
    )
    (tmp_path / "a.py").write_text(source, encoding="utf-8")
    assert chunks(parse_code_to_nodes(tmp_path), "a.py") == {("first", 4, 5), ("second", 8, 9)}


def test_generated_ids_do_not_end_up_in_the_code():
    nodes = parse_code_to_nodes()
    assert not [n for n in nodes if "node_id" in n.text]
    policy = next(n for n in nodes if n.metadata["scope_path"] == "RetryPolicy")
    assert "def execute(" in policy.text and "last_error" not in policy.text


def test_summary_links_a_method_to_its_class():
    summary = {s["scope_path"]: s for s in summarize_node_hierarchy(parse_code_to_nodes())}
    method = summary["RetryPolicy.execute"]
    assert (method["hierarchy_level"], method["parent_hierarchy"]) == (2, "RetryPolicy")
    assert (method["start_line"], method["end_line"]) == (61, 86)


def test_a_file_that_is_not_valid_python_is_still_searchable(tmp_path):
    (tmp_path / "old.py").write_text("print 'python two'\n))) = nonsense\n")
    (tmp_path / "good.py").write_text("def fine():\n    return 1\n")
    (tmp_path / "empty.py").write_text("")
    nodes = parse_code_to_nodes(tmp_path)
    assert {n.metadata["file_path"] for n in nodes} == {"old.py", "good.py"}
    assert all(n.metadata["start_line"] >= 1 for n in nodes)

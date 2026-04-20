"""
Converts all .py files in the curriculum to interactive Jupyter notebooks.
Splits on section headers, converts comments to markdown, code to code cells.
"""

import json
import re
import os
import glob


def make_cell(cell_type, source):
    """Create a notebook cell."""
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.rstrip("\n").split("\n") if isinstance(source, str) else source,
        "outputs": [] if cell_type == "code" else [],
        **({"execution_count": None} if cell_type == "code" else {}),
    }


def fix_source(lines):
    """Ensure each line ends with \n except the last."""
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line if line.endswith("\n") else line + "\n")
        else:
            result.append(line.rstrip("\n"))
    return result


def parse_py_to_cells(content, filename):
    """Parse a Python file into notebook cells."""
    cells = []
    lines = content.split("\n")

    # Extract module docstring for the title cell
    docstring = ""
    if lines and lines[0].strip() == '"""':
        end = None
        for i in range(1, len(lines)):
            if '"""' in lines[i]:
                end = i
                break
        if end:
            docstring = "\n".join(lines[1:end])
            lines = lines[end + 1:]
    elif lines and lines[0].strip().startswith('"""'):
        # Single-line opening like """Title
        doc_lines = [lines[0].replace('"""', '').strip()]
        for i in range(1, len(lines)):
            if '"""' in lines[i]:
                doc_lines.append(lines[i].replace('"""', '').strip())
                end = i
                break
            doc_lines.append(lines[i])
        if end:
            docstring = "\n".join(doc_lines)
            lines = lines[end + 1:]

    if docstring.strip():
        # Convert docstring to markdown title
        ds_lines = docstring.strip().split("\n")
        title = ds_lines[0].strip()
        rest = "\n".join(ds_lines[1:]).strip()
        # Remove === underlines
        rest = re.sub(r'^=+$', '', rest, flags=re.MULTILINE).strip()
        md = f"# {title}"
        if rest:
            md += f"\n\n{rest}"
        cells.append(make_cell("markdown", md))

    # Now parse the remaining lines into sections
    current_code = []
    current_comments = []

    def flush_comments():
        nonlocal current_comments
        if current_comments:
            # Convert comment block to markdown
            text = "\n".join(current_comments)
            if text.strip():
                cells.append(make_cell("markdown", text))
            current_comments = []

    def flush_code():
        nonlocal current_code
        if current_code:
            code_text = "\n".join(current_code).strip()
            if code_text:
                cells.append(make_cell("code", code_text))
            current_code = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Section header: # ====... or print("="...)
        if re.match(r'^# [=]{10,}', stripped):
            flush_code()
            flush_comments()
            # Collect the section header block
            header_lines = []
            i += 1
            while i < len(lines) and (lines[i].strip().startswith('#') or lines[i].strip() == ''):
                comment = lines[i].strip()
                if comment.startswith('# '):
                    text = comment[2:]
                    if not re.match(r'^[=]{5,}$', text):
                        header_lines.append(text)
                elif comment == '#':
                    header_lines.append('')
                elif comment == '':
                    if header_lines:
                        break
                i += 1
            if header_lines:
                # Make first line a heading
                title = header_lines[0].strip()
                rest = "\n".join(header_lines[1:]).strip() if len(header_lines) > 1 else ""
                # Detect numbering like "1." or "Part 1:"
                if re.match(r'^\d+\.', title) or re.match(r'^Part \d', title, re.IGNORECASE):
                    md = f"## {title}"
                else:
                    md = f"## {title}"
                if rest:
                    md += f"\n\n{rest}"
                cells.append(make_cell("markdown", md))
            continue

        # print("=") section dividers — skip the print/divider, capture context
        if re.match(r'^print\(["\']={5,}', stripped):
            flush_code()
            flush_comments()
            # Skip the divider print, grab the title print if next
            i += 1
            title = ""
            while i < len(lines):
                s = lines[i].strip()
                if re.match(r'^print\(["\']={5,}', s):
                    i += 1
                    break
                elif s.startswith('print('):
                    # Extract string from print()
                    m = re.search(r'print\(["\'](.+?)["\']\)', s)
                    if m:
                        title = m.group(1).strip()
                    elif re.match(r'^print\(["\']', s):
                        m2 = re.search(r'["\'](.+?)["\']', s)
                        if m2:
                            title = m2.group(1).strip()
                    i += 1
                else:
                    break
            if title:
                cells.append(make_cell("markdown", f"## {title}"))
            continue

        # Block comment (multiple consecutive # lines)
        if stripped.startswith('#') and not stripped.startswith('#!'):
            flush_code()
            comment_block = []
            while i < len(lines) and (lines[i].strip().startswith('#') or lines[i].strip() == ''):
                c = lines[i].strip()
                if c.startswith('# '):
                    text = c[2:]
                    if re.match(r'^[=-]{5,}$', text):
                        # Section divider — break and let the section handler deal with it
                        break
                    comment_block.append(text)
                elif c == '#':
                    comment_block.append('')
                elif c == '':
                    # Empty line might end the comment block
                    # Peek ahead — if next non-empty line is also a comment, continue
                    j = i + 1
                    while j < len(lines) and lines[j].strip() == '':
                        j += 1
                    if j < len(lines) and lines[j].strip().startswith('#'):
                        comment_block.append('')
                        i += 1
                        continue
                    else:
                        break
                i += 1
            if comment_block:
                cells.append(make_cell("markdown", "\n".join(comment_block)))
            continue

        # Empty lines — skip between sections
        if stripped == '':
            if current_code:
                current_code.append(line)
            i += 1
            continue

        # Code line
        current_code.append(line)
        i += 1

    # Flush remaining
    flush_code()
    flush_comments()

    # Fix source formatting
    for cell in cells:
        cell["source"] = fix_source(cell["source"])

    return cells


def create_notebook(cells):
    """Create a notebook dict from cells."""
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }


def convert_file(py_path):
    """Convert a single .py file to .ipynb."""
    with open(py_path) as f:
        content = f.read()

    filename = os.path.basename(py_path)
    cells = parse_py_to_cells(content, filename)

    if not cells:
        return None

    notebook = create_notebook(cells)

    ipynb_path = py_path.rsplit('.', 1)[0] + '.ipynb'
    with open(ipynb_path, 'w') as f:
        json.dump(notebook, f, indent=1)

    return ipynb_path


def main():
    base = "/home/ammydeen/learning/ml-from-scratch"
    py_files = sorted(glob.glob(f"{base}/module*/step*/*.py"))

    # Skip the converter itself and already-converted files
    skip = {"convert_to_notebooks.py", "__init__.py"}

    converted = 0
    skipped = 0
    errors = []

    for py_path in py_files:
        filename = os.path.basename(py_path)
        if filename in skip:
            continue

        # Skip if .ipynb already exists (like gradient_playground.ipynb)
        ipynb_path = py_path.rsplit('.', 1)[0] + '.ipynb'
        if os.path.exists(ipynb_path):
            skipped += 1
            continue

        try:
            result = convert_file(py_path)
            if result:
                converted += 1
                # Print short relative path
                rel = os.path.relpath(result, base)
                print(f"  Created: {rel}")
            else:
                errors.append(f"No cells: {py_path}")
        except Exception as e:
            errors.append(f"Error {py_path}: {e}")

    print(f"\nDone: {converted} notebooks created, {skipped} skipped (already exist)")
    if errors:
        print(f"Errors ({len(errors)}):")
        for e in errors:
            print(f"  {e}")


if __name__ == "__main__":
    main()

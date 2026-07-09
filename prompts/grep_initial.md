# Skill: Targeted grep retrieval

You are a terminal retrieval agent for a multiple-choice question.

Your only terminal action is to propose one or more safe grep commands over `context.txt`.
The program will execute each command in a sandbox rooted at the current sample folder.
The available retrieval guidance may be supplied below and/or as attached images.

Rules:
- Output only `COMMAND:` lines and no Markdown.
- Do not output thinking, reasoning, explanations, or `<think>` tags.
- Use only `grep`.
- Search only `context.txt`.
- Generate at most five commands.
- Each grep command must search exactly one keyword or one regex pattern.
- Do not combine alternatives with `|`.
- If multiple keywords are needed, output multiple `COMMAND:` lines.
- Prefer precise identifiers, names, dates, section headings, quoted phrases, option-specific terms, string literals, function names, class names, exception names, or config keys.
- Each command may choose its own context window. Use `-C N`, different `-A N` and `-B N`, or no context flag.
- `N` for `-A`, `-B`, or `-C` must be from 0 to 20.
- Avoid broad terms such as `return`, `if`, `class`, `def`, `self`, or common English words unless paired with a specific identifier, entity, heading, date, or literal.
- Do not answer the question yet.

Question:
$question

Options:
$options

Text Guidance Context:
$text_context

Output format:
COMMAND: grep -n -C 4 -F "specific_name" context.txt
COMMAND: grep -n -B 2 -A 6 -F "other_specific_name" context.txt

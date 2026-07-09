Extract the context passages that are useful for answering the question.

Rules:
- Do not answer the question.
- Do not modify the extracted text.
- Keep the extracted text exactly the same as in the original context whenever possible.
- Do not output thinking, reasoning, explanations, or `<think>` tags.

The available context may be supplied below and/or as attached images.

Question:
$question

Options:
$options

Text Context:
$text_context

Output format:

Textual Evidence:
<EXTRACTED>
<extracted textual evidence>
</EXTRACTED>

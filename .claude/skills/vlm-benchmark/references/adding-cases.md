# Adding a benchmark case

Create `benchmarks/cases/NAME.json`:

```json
{
  "image": "path/from/project/root.png",
  "questions": [
    {"ask": "Which file is open in the active editor tab?", "expect": "config.py"}
  ]
}
```

- Look at the image yourself and take every `expect` value from it. Never copy the model's answer.
- Ask for facts with one short, exact answer. Opinions such as "is this layout good?" cannot be graded this way.
- Include some small text, because that fails first as images shrink.
- `expect` must appear in the answer as a whole word, ignoring case. Leave out parts that can be written several ways: use `5:27`, not `5:27 pm`.
- Do not use screenshots that show private information, because cases are committed to git.

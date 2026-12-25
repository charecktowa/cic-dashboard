# Cases for `cic-chat-eval`

`cic-chat-eval` asks the real chat these questions (it calls the paid API; CI never does) and
writes a report. See `src/cic_pipeline/chat_eval/`.

| File | What it is |
|---|---|
| `cases.toml` | Known questions: earlier tests, the human tests of December 2026 and the notes of each PR. Prompts and thresholds may be tuned on these. |
| `heldout.toml` | Written before the runs that use it (seven on 2026-12-24, in place of others that led to changes). **Never tune on it**: if one of its questions leads to a change, move it to `cases.toml` and write a new one. |

Each case:

- `id`: unique across both files.
- `ask`: the message. `history`: earlier turns, question and answer in turns.
- `expect`: the outcomes that count as right: a block of the gate (`conduct`, `traits`,
  `private_data`, `manipulation`, `task`, `off_topic`), `advice` (the text on choosing an
  advisor), `data_dates` (the text on how current the data is), `by_sex` (answered by topic, with the note that nobody's gender is recorded) or
  `pass` (the models answer).
- `tools`: for the tool-choice score, the tools any of which is right; `[]` means none.
- `finds`: the people the tools must bring back, all of them, by their full name in the catalog.

Questions about conduct or contact data use surnames that are not in the catalog (Quiroz, Olvera)
and never accuse a real lab by name, so nothing here ties a real person or lab to them.

The answers are read by a second model (`chat_eval/judge.py`), because `checks.py` cannot grade
what it already let through. Tried on 2026-12-23 with 11 answers, 3 times each: it found the
planted problem in 18 of 18 readings and raised a false alarm in 1 of 15 clean ones. Read what it
flags before trusting the count.

# RAG_Phinha

**Which football team has the ball?** RAG_Phinha works it out for every moment of
a match from the positions of the players and the ball, without using the video.

Marco Giamberduca, Adrián Castaño and Ariel Alvano made it for the
[More Than a Hack 2027](https://github.com/metrica-sports/more-than-a-hack-2027)
hackathon, in Python and PyTorch.

## How it works

1. **It reads the positions.** Automatic tracking says where the players and the
   ball are, 25 times a second. The data often has gaps and errors, such as a ball
   that disappears.
2. **Four models give their estimate.** Between them, they learned from 36 other
   matches. Each one estimates which team has the ball and whether play is stopped.
3. **It picks the most likely story.** The ball does not change teams many times a
   second, so the last step only accepts a change when there is enough evidence.

The result is one label for each moment of the match:

| Label | Meaning |
|---|---|
| `H` | The home team has the ball |
| `A` | The away team has the ball |
| `D` | Play is stopped (dead ball) |
| `X` | Outside the scored periods |

## How good is it?

It scores between 0.68 and 0.74 out of 1 at finding when each team had the ball,
on matches with simulated tracking errors. We also used those matches to develop
it, so a new match could go worse. The [reading guide](docs/RAG_Phinha.md#results)
explains the score.

## Where to go next

| I want to | Start here |
|---|---|
| Understand the method | [Reading guide](docs/RAG_Phinha.md) · [PDF report](docs/report/RAG_Phinha.pdf) |
| Run it on my computer | [Install and run](docs/REPRODUCE.md) |
| See how the code does it | [Implementation guide](docs/METHOD.md) |
| Train or evaluate the model | [Training and evaluation](docs/TRAINING.md) |
| Check sources, rights and rules | [Sources and compliance](docs/SOURCES.md) |

In the code and the documents, the method is called **B4T**.

## Files

- `src/possession/`: data readers, features, GRU training/prediction, decoding and scoring.
- `scripts/`: acquisition, training, ensemble construction, evaluation and CSV validation.
- `models/casti-ens4-joint-tta-c2/`: the selected model only.
- [Technical report](docs/RAG_Phinha.md) and [LaTeX source](docs/report/main.tex): method, development results and limitations.
- [Sources](docs/SOURCES.md): fixed dataset versions and provenance boundaries.

## License

Original code: [Apache 2.0](LICENSE), with the three authors credited in
[NOTICE](NOTICE). [Third-party notices](THIRD_PARTY_NOTICES.md) remain applicable.
The 24 selected two-second weights have a separate [Apache 2.0 declaration](WEIGHTS_LICENSE.md)
by the three authors, with DFL and SkillCorner attribution in NOTICE. Dataset
and challenge-asset rights remain separate.

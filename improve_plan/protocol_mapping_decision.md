# Protocol Mapping Decision

Date: 2026-05-27

## Decision

For the completed Exp C attempt, keep the current lyy13 segmentation head and train only from sources already stored in the lyy13-style `segdata` layout.

Target protocol:

| id | class |
| ---: | --- |
| 0 | background |
| 1 | distant_obstacle |
| 2 | lawn |
| 3 | road |
| 4 | dynamic object |
| 5 | static object |
| 6 | wall obstacle |
| 7 | vehicle obstacle |
| 8 | pole |
| 9 | Impassable obstacle |
| 10 | depression obstacle |
| 11 | grass_bush |
| 12 | limb_bush |
| 255 | ignore |

## Reason

Exp A and Exp B mixed raw foreground12-style `12mask` labels into the lyy13 training target. The loader does not remap labels, so the same channel received conflicting supervision. This produced broad regression.

## Safe Rule Used In Exp C

- Use lyy13 identity mapping only: `0..12 -> 0..12`, `255 -> 255`.
- Exclude raw `12mask` sources whose semantics are not proven to be lyy13.
- Exclude `remote_val_data_raw/ord_08_pre`, `ord_09_pre`, and `ord_10_pre` from training.

## Current Status

This protocol decision fixed the most severe protocol conflict, but it did not pass acceptance. Exp C remains below baseline on 08-10 and also regresses 01-07.

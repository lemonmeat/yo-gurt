# Cup detector

Survey sweeps the wrist camera across the table once and maps every cup it sees; Check then turns to
the cup the recipe needs and centres on it. The cups all look the same and stand side by side, so this
model has to find **each** cup in a picture, with its own box. The ready-made model
(`uv run python -m yogurt.train.detector pretrained`) knows COCO's "cup" in general; this dataset
teaches a model your cups, through your wide-angle lens.

## Several cups per picture: box every one

Yes, most training pictures should hold several cups, each with its own box, because that is what the
robot sees. Two rules matter more than anything else:

- **Every cup in a picture gets a box.** A cup left unboxed is taught as "not a cup": the detector
  learns to miss it. If a picture has a cup you cannot box well (a sliver at the very edge), box what
  is visible or delete the picture.
- **Cups that touch or overlap get separate boxes**, each around the part of that cup you can see.
  Otherwise the detector learns to merge neighbours into one box, and Survey counts one cup too few.

Mix in single-cup pictures, pictures with a cup held in the gripper while others stand on the table, and
pictures with no cup at all (**No cup**). Empty cups and cups with each ingredient are all the one class,
"cup".

## 1. Take pictures (Lab → Wrist images → Cup detector)

1. Press SAFE STOP, then **Survey pose** under "Put the arm in place". This is the view Survey and Check have.
2. Put 2–4 cups on the table, press **Start saving** (2 per second is fine), and turn the arm with
   **Pan −5° / Pan +5°** so the cups cross the whole picture. Press **Stop saving**.
3. Move the cups (closer together, further apart, nearer, further) and repeat. Work through the list
   the Lab shows under the buttons.

Aim for 300+ pictures with cups (at least a third of them with 2 or more) and 50+ without, in at least
6 separate bursts (each Start/Stop makes its own folder, and whole folders are held out to test the
model honestly).

## 2. Draw the boxes (Lab → Wrist images → Cup detector → **Draw boxes**)

Each unlabelled picture appears in turn. Drag a tight box around **each** cup (they are numbered as you
draw), then press **Save boxes** (Enter); or **No cup in this picture** (N). Click a box to select it and
press **Remove box** (X) to delete it; X with nothing selected removes the last one. If a detector is
already loaded, its guesses are drawn dashed: remove the wrong ones, add any cup it missed, then save.
Untick **show the detector's guesses** to start every picture empty (when the loaded model finds the
wrong thing, such as the old yellow-cube detector).
Click any picture in a burst to check or correct its boxes later (**Forget the label** removes them).
Boxes are stored in `labels/` in YOLO format, one line per cup, mirroring `images/`; deleting a picture
in the Lab deletes its boxes too. Labels drawn before (one box per picture) still read as they were.

## 3. Train

```bash
uv run python -m yogurt.train.detector train
```

Fine-tunes YOLO11s for 80 epochs on one class, "cup": minutes on a GPU, about an hour on a laptop CPU
for 300 pictures (`--epochs 40` is a reasonable shortcut). It prints how many boxes and multi-cup
pictures it has, precision/recall on the held-out bursts, and writes `models/yogurt_detector.onnx`
(the file name stays). `hailo` then compiles it for the AI HAT+ 2 (see the module's docstring).
`check.confidence` in `config/robot.yaml` is the score needed to count as a cup; the wrist video shows
every detection with its score during Survey and Check.

Note: Ultralytics YOLO and its weights are AGPL-3.0 licensed.

# Grasp verification: is the cup in the gripper?

While making a drink, Verify does not use this model: the cup stays level where it was grasped, and the
gripper's position decides (stopped part-shut, `cups.held_pct`; the operator's Held / Not held overrides).
This model judges grasps without a recipe (Check with no plan, the autopilot), lifted to the survey pose.

After the grasp, the arm lifts to the Verify pose (the `survey` pose, gripper left as it is) and
this model looks at the wrist picture: `held` or `empty`. `empty` sends the robot back to Check.

The model sees only the gripper box (`gripper_box` in `config/robot.yaml`), the square of the wrist
picture around the gripper that the hand-off model also uses: the cup in the jaws gets more detail and
the background drops out. The wrist video draws it as the white **gripper box**. Pictures are saved
whole, so a new box needs only a retrain; the box a model was trained on is in `models/grasp_verify.json`,
and the robot page says the model needs retraining if `gripper_box` changes afterwards.

## Record (Lab → Wrist images → Grasp check — held / empty)

The pictures must be taken in the Verify pose, which the robot reaches by itself. The buttons under
"Put the arm in place" step it there:

1. **Idle**, then **Look for a cup**, **Cup centred**, grasp with the leader arm or by hand, and
   **Grasp done**.
2. The robot lifts and waits in **Verify**. While it waits, choose the label, press **Start saving**,
   and vary the scene for 10–15 s (turn the cup slightly in the jaws, change the light, move things
   in the background). Press **Stop saving**.
3. Press **Not held — go round again** (Check → Grasp → Verify) for the next burst.

For `empty`, let the grasp miss on purpose: gripper closed on nothing with the cup still on the
table, gripper half open, no cup in sight. The UI lists the situations to cover.

Aim for 300+ pictures per label in at least 5 bursts each. Keep the two labels roughly balanced.

Check each burst in the Lab afterwards: delete pictures that show the wrong thing (shift-click to
select a run of them), and if a whole burst was saved with the wrong label selected, **Move burst
to …** fixes it.

## Train

```bash
uv run python -m yogurt.train.classifier grasp_verify
```

A few minutes on a laptop. It prints accuracy on held-out bursts and writes
`models/grasp_verify.onnx`. During Verify the wrist video shows P(held) against `verify.threshold`
(`config/robot.yaml`).

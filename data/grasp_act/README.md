# Demonstrations for the ACT policies: grasping a cup, pouring from it

Two policies learn from demonstrations given with the leader arm. Each sees the wrist picture and the
six joint angles and outputs the next joint targets. The record dialog's first choice says which one a
dataset is for; the Lab keeps it with the dataset (`kind.json`) and never mixes the two in a collection
or a move.

| | **Grasp a cup** (`models.act_grasp`) | **Pour from a held cup** (`models.act_pour`, `pour.mode: act`) |
|---|---|---|
| Starts | the survey pose, the cup nearest the middle centred by Check | an ingredient cup held upright near the target cup, put level at `pour.height_m` (where Carry leaves it) |
| You show | grasping the cup **from the side** (gripper near horizontal), lifting it ~5 cm, holding still | moving the cup over the target cup and **tipping it with wrist roll** until it pours |
| End Episode | once it is lifted and still | at the tip, as it starts to pour: the robot itself holds it there for as long as the amount needs (`pour.seconds`), then tips it back |
| Wrist roll | **locked** (Keep wrist roll fixed): the robot never turns it while holding a cup | free: it is what pours |
| Put on the table | 2–4 identical cups side by side: it must learn to take the middle one | the target cup, and the others where they would stand |

Grasp datasets recorded before the coffee pivot (yogurt, from above) are not useful for the side grasp:
start new ones.

## Once: set up the leader arm

```bash
lerobot-find-port                                   # with only the leader plugged in
lerobot-calibrate --teleop.type=so101_leader --teleop.port=<port> \
    --teleop.id=leader_config --teleop.calibration_dir=config
```

That writes `config/leader_config.json`. Put the leader's port in `leader.port` and the follower's
in `arm.port` in `config/hardware_laptop.yaml` (with two arms plugged in, `auto` cannot tell them apart).
Teach the `survey` pose before recording anything: every demonstration starts from it, so changing
it later means recording again.

## Record (the Lab: robot page → **Lab →**, or <http://127.0.0.1:8080/lab>)

The Lab works like Hugging Face's [LeLab](https://github.com/huggingface/leLab): a session records a
set number of episodes into one dataset, each a timed **recording** phase followed by a timed
**reset** phase. Each episode starts wherever the arm is, so takes can begin from any pose (for example
where the trained policy goes wrong). Tick **Start each episode from the survey pose** to have every
episode start exactly where the real run does instead: Check finds and centres the cup first.

1. Press **SAFE STOP** (or let the robot sit in Idle) and put the cup within reach.
2. **New dataset** (or pick a dataset and **Record more** to add to it). Choose the number of
   episodes, the episode time, the reset time and whether to start from the survey pose, then
   **Start recording**.
3. Each episode then goes:
   - **Finding the cup** (only when starting from the survey pose) — Check sweeps and centres on the
     cup. Without a trained detector, put the cup in the middle of the wrist picture and press
     **Cup is centred** (→).
   - **Match the leader arm** — bring the leader to the follower's pose; the screen names the joint
     that is furthest off. Recording starts by itself when they match, so the follower never jumps.
   - **Recording** — grasp the cup, lift it about 5 cm, hold still for a second, then **End Episode**
     (→). **Re-record** (Delete or ←) throws the take away. A take that reaches the episode time is
     discarded and recorded again, as in LeLab: only episodes you end yourself are kept.
   - **Reset** — nothing is recorded and the leader still drives the arm: put the cup somewhere new,
     open the gripper and leave the arm where the next take should start. When the reset time runs out
     (or you press **Start Next Episode**) the next episode begins from there (from the survey pose: the
     arm first moves there **by itself**); three beeps warn you three seconds before. Reset time 0 waits
     for the button instead.
4. After the last episode, put the cup down in the reset phase and press **Finish Session**. The arm
   then holds where it is (Safe Stop).

**Pour takes** go the same way, with these differences: there is no Check. In the reset, grasp an
ingredient cup with the leader arm (a dry stand-in such as rice is kinder to the electronics than liquid)
and hold it upright near the target cup. With **Start each take level** ticked (the default), the robot
then puts it level at `pour.height_m`, as its own Carry does, before you take over. Vary where the target
cup stands relative to the gripper (a few cm and degrees either way), since Carry only gets it roughly
right. End the take at the tip; do not hold the pour in the take, and do not tip back.

Space (SAFE STOP) pauses the session: the take in progress is discarded and **Resume** starts that
episode again (from where the arm is, or from Check). **Stop recording** ends the session early; everything saved so far is
kept. Esc (KILL) also ends it and keeps what was saved. The dataset is only readable once a session
has ended one of these ways: a session cut off by a crash or power cut leaves a dataset that LeRobot
cannot open (the Lab marks it unreadable; delete it).

## Perturbed takes (DART)

The form's **Perturbed takes (%)** (default `dart.fraction` in `config/robot.yaml`, 50 %) picks that
share of takes at random. In a perturbed take the follower is sent the leader's pose **plus a small,
smooth, slowly wandering offset** (a few degrees per joint, never the gripper), while the dataset
saves the **clean leader pose** as the action. The status line says PERTURBED. Just do the grasp as
usual and steer the follower back onto the cup when it drifts. That gives the policy examples of
"slightly off-track → what to do about it", which clean demonstrations never contain (DART, Laskey
et al. 2017), so a trained policy recovers from its own small errors instead of compounding them.

- In the episode browser the joint trace shows it: in a perturbed episode `state` wanders a few
  degrees off `action`. `data/grasp_act/<name>/dart.json` lists which episodes were perturbed
  (deleting episodes keeps it right).
- Size the noise like the errors your policy makes (`dart.sigma_deg`, per joint). Too little and it
  never leaves the clean path; too much and the demonstrations become a fight. Shoulder and elbow
  move the hand most per degree, so they get the smallest values.
- DART only covers drift as large as the noise. For bigger failures of a trained policy, record
  corrections (below).
- Half the takes (the default) stay clean, so the policy also sees the motion undisturbed.

## Corrections: the policy drives, you take over (HG-DAgger)

Once a first policy is trained, the most useful data is no longer more clean demonstrations: it is
what to do from the states **this policy** gets itself into, which no clean demonstration visits (the
cube policy ignored the cube as soon as it started somewhere its demos never had). Tick
**Corrections** in the record dialog (HG-DAgger, Kelly et al. 2019):

1. Load the policy: for grasps choose it in the grasp model menu on the robot page; for pours set
   `pour.mode: act` and `models.act_pour` and restart.
2. Each take starts as usual (Check for grasps, level start for pours). Then **the policy drives**
   (blue: POLICY DRIVING) while you hold the leader arm.
3. The moment it goes wrong (heads for the wrong cup, hovers, misses, tips too early) press **Take
   over** (T). The follower stops where it is; bring the leader to it (as at every start) and finish the
   job yourself, then **End Episode**. Only your part is recorded, marked **CORRECTION**. If the policy
   uses up the episode time it is taken over automatically.
4. If it thinks it is done (the gripper stopped on the cup / the cup is tipped `pour.tilt_deg`), the arm
   holds and asks: **Policy did it** (→) records nothing and counts the episode as done; **Take over**
   if it is not right.

The recording screen keeps score: how many runs needed no help. That share, over 10+ runs from
marked spots, is the honest measure of a checkpoint; compare checkpoints with it rather than by
training loss. Record corrections into a dataset of their own, never perturbed, and train on a
collection of it plus the full demonstrations (fine-tune the same policy or train again on both). Take
over early rather than late: a correction that starts from a mess you let get worse teaches the mess.

## Review and delete episodes (the Lab)

Pick a dataset to see its episodes. Each one plays back from the dataset's own video file, with a
trace of every joint underneath (hover to read the values, click to jump). ↑/↓ change episode, ←/→
step one frame.

- **Delete episode** removes the one on screen; tick several in the list and press **Delete** to
  remove them in one go (faster: each deletion rewrites the dataset and re-encodes the video files it
  touches). The episodes after a deleted one are renumbered. A dataset cannot be emptied this way:
  delete the whole dataset with the trash button instead (you type its name to confirm).
- Nothing can be deleted while a recording session is running.

What makes good demonstrations

- 50 to start with; 100+ if the cup can be anywhere within reach. Spread the cup over the whole
  area and at different rotations.
- Do it the same way every time: same approach direction, one smooth motion, no hesitating or
  re-gripping. End every demonstration the same way (lifted, still). Delete the ones that are not.
- Aim for 5–10 s each and an episode time of about 20 s. Set `grasp.duration_s` in
  `config/robot.yaml` to a little more than your longest one: the policy runs for that long before Verify.
- Keep the gripper camera view clear of your hands and the leader arm.

Each dataset is a standard LeRobot dataset in `data/grasp_act/<name>/` (repo id `local/<name>`, wrist
video at 640×360, 30 fps, `observation.state` and `action` as the six joint values). New episodes can
only be added to a dataset recorded with the same frame rate and picture size.

## Clean (the Lab)

Under each episode's video:

- **[ Trim start here** / **Trim end here ]** (keys `[` and `]`) keep only part of a take, from the
  frame on screen. Use it to cut the fumbling at the start or the drifting after the hold.
- **Trim all to the grasp** (under the training command, grasp datasets) does that for every take you
  have not trimmed by hand: it keeps from a quarter second before the leader first moves to half a
  second after the arm is still with the gripper shut (lifted and held). Idle frames at the start teach
  the policy to stand still; seconds of holding after the lift dilute the rest. Takes where it finds no
  such moment are left alone. Look through a few, then update the cleaned copy.
  **Keep whole take** undoes it. The orange bar and the grey shading on the joint traces show what is kept.
- **Disable** (key `D`) leaves a take out of training without deleting it. **Enable** brings it back.

These edits are stored on the robot computer in `data/grasp_act/<name>/cleaning.json`, next to
the recording, and are never applied to it, so they can all be undone. `lerobot-train` cannot read
them, so press **Make cleaned copy** (under the training command): it writes `<name>-clean`, a normal
dataset with the disabled takes left out and the trims applied. Train on that copy. The Lab says
when the copy is out of date because you edited (or recorded) more since. Making the
copy takes seconds: it links the original video files (no extra disk space, nothing re-encoded) and
writes only new frame rows, so a trim just moves where each episode starts and ends in the video.

## Collections: several datasets as one (the Lab)

To train on several datasets at once (different scenes, short and long takes), press **New
collection**, tick the datasets and give it a name. A collection shows up in the Lab like any dataset,
tagged **COLLECTION**, and `lerobot-train` reads it as one dataset. Training shuffles every frame of it,
so the takes of all its datasets are mixed in every batch. Each dataset counts in proportion to its
frames.

- It copies nothing: its videos are hard links to its datasets' own video files, so it only takes the
  room of its frame rows: under 1 MB for 30 takes, whose videos take about 170 MB.
- It uses each dataset as you cleaned it: disabled takes are left out and trims are applied. No
  `-clean` copies are needed, and they cannot be added.
- When one of its datasets changes (recorded into, cleaned, episodes deleted or moved), the Lab
  rebuilds the collection the next time you open it, and before every upload. That takes seconds.
- It is read-only: trim, disable or delete takes in the dataset they come from. Each episode says
  where it comes from (click the name to go there). **Edit collection** changes which datasets are in
  it. Deleting a collection never touches its datasets.
- All its datasets must have been recorded at the same frame rate and picture size.
- If one of its datasets is deleted, the collection keeps its last build. Edit the collection to
  leave that dataset out before uploading it.

To train on another machine, copy the collection's folder: `cp -r` and `rsync` copy the linked
videos as ordinary files, so the copy needs nothing else. An uploaded collection is an ordinary
LeRobot dataset on the Hub, videos included.

## Upload to Hugging Face (the Lab)

**Upload to Hugging Face** (under the training command) pushes the dataset on screen to the Hub as a
LeRobot dataset, private by default. The first time, paste an access token with Write permission
(huggingface.co/settings/tokens). It is saved on the robot computer like `hf auth login` would
(`~/.cache/huggingface/token`). Upload the `-clean` copy to share the cleaned version. It carries
the original video files whole, so footage from disabled takes is in them, but not in the index.

## Train

The Lab shows this command for the dataset on screen (with **Copy**); for a dataset called `<name>`:

```bash
uv sync --extra train
lerobot-train \
  --dataset.repo_id=local/<name> --dataset.root=data/grasp_act/<name> \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --output_dir=outputs/act_<name> --steps=60000 --batch_size=8 --wandb.enable=false
```

Use `--policy.device=mps` on an Apple laptop or `cpu` anywhere; a GPU takes a couple of hours, a
laptop much longer. To train on another machine, copy the `data/grasp_act/<name>` folder there.
Then install the result:

```bash
mkdir -p models && cp -r outputs/act_<name>/checkpoints/last/pretrained_model models/act_grasp
```

Restart the app or press **Reload models**. In Grasp the status line shows the policy's gripper
command and the time left; whatever the policy outputs still goes through the arm's speed and range
limits. If a grasp fails, Verify sends the robot round again by itself.

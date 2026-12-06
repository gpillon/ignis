---
status: accepted
---

# A model ships as one `.ignis` file that says what it is

A `.ninfer` model is several files: the weights, the MTP head, the vision encoder, and a sidecar beside each, and its
directory is closed, so it cannot say more of itself. A file lost or renamed takes information with it. A `.ignis`
holds the parts of a model and their metadata behind one index, whose format is ignis's own
([the format](../formats/ignis-file.md)). Qwen4-35B-A3B is the first model to ship in it. `.ninfer` files load as
before (ADR 0002), and the published models move later.

- **Parts may be in one file or in several, and a load is the same either way.** Every file says which model it
  belongs to, which piece it is and how many there are, so ignis loads a split model from its pieces as they are,
  whichever it is given. Joining is a convenience.
- **A file that holds only parts loaded on their own may be absent** while they are off (the MTP head, the vision
  encoder), so the text model can be downloaded alone. A part that is asked for is refused by its file's name, before
  anything is loaded.
- **Such a part can come later, in a file of its own beside the model's**, as Qwen4-35B-A3B's DFlash2 drafter, made
  after its model was published (#818). The file names the model it is added to, hash included, and holds its own index of
  the parts it adds; a reader looks for it under `<model>.<part>.ignis` when the model's index has no such part. So
  whoever has the model downloads the new part alone, and the model's file, its hash and the state it names stay as
  they are. The file requires a feature, so an older ignis refuses it by name.
- **A start checks the index and the sizes, and costs no time.** A command checks every byte. The hash that names the
  model in retained state is recorded in the index, so nothing is hashed at start.
- **The model's hash covers its own parts, not those loaded on their own** (the MTP head, the vision encoder), so a
  new version of one of them changes no state's identity. Each part records its version, its date and the model it
  belongs to; nothing chooses between parts by them yet.
- **A required feature that ignis does not know refuses the file by name.** There is no compression: the weights
  barely compress (the experts 0.5%, the MTP head 2%, the n-gram table 8%). One may come later as a feature.

## Considered Options

- **More metadata in `.ninfer`**: its directory is closed, and changing it would break every file and reader there is.
- **A split as a raw cut of the bytes**: each piece would say nothing of itself, and ignis would have to join them
  before a load.
- **The index repeated in every piece**: any copy could be edited, and they would then disagree. A piece names the
  file that holds the one index instead.
- **A part that comes later, written into the model's file**: whoever has the model would download it again, and a
  file that was checked would change under them.

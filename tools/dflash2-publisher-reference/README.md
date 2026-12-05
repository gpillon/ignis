# dflash2-publisher-reference

`publisher_reference.py` runs the drafter's publisher's code (SpecForge @ `9d585d67`, its DFlash2 model and candidate selector, BF16 on the CPU) on ignis's recorded taps and writes its drafts as an `ignis-dflash2-reference-v1` file, for #814's GPU test to hold ignis to (GitHub #813, #814); how it reads the config, the weights and the inputs is in its docstring, and `test_publisher_reference.py` checks its own logic without torch.

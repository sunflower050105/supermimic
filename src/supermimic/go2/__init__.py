"""Unitree Go2 flat-ground velocity tracking, trained with SuperMimic.

The released SuperMimic code tracks reference motions on the G1. This package
replaces the motion-specific half (env, world-model env, reward, termination,
runner) for a velocity-command task on the Go2 and reuses the core unchanged:
``Dynamics``, the gencoord representation, the world-model learner, the BPTT /
actor-critic learners and the replay buffer. See ``docs/go2_velocity.md``.
"""

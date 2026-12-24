"""Stairs terrain for the Go2 velocity task, and a height map of it.

The terrain is built from mjlab's box primitives: flat ground and up and down
pyramid stairs, one column each, with the step height rising along the
curriculum rows. Every terrain geom is an axis-aligned box, so its top surface
can be rasterized exactly into a height map. The simulator (the PPO critic's
scan) and the world model (the imagined scan of the height-scan upper bound)
both read the ground through ``TerrainHeightMap.height``, so they see the same
heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.primitive_terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainOutput

from supermimic.go2.velocity_terms import heading_cos_sin

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.go2.config import Go2StairsCfg

FLAT, STAIRS_UP, STAIRS_DOWN = "flat", "stairs_up", "stairs_down"
"""Sub-terrain names, in column order."""


@dataclass(kw_only=True)
class RandomTreadPyramidStairsCfg(SubTerrainCfg):
  """mjlab's pyramid stairs with the tread drawn per tile, as JEPLO draws it.

  ``inverted=False`` is a pyramid (spawn on the top platform, walk down);
  ``inverted=True`` is a pit (spawn at the bottom, climb out).
  """

  step_height_range: tuple[float, float]
  tread_range: tuple[float, float]
  platform_width: float = 1.0
  inverted: bool = False

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    cls = (
      BoxInvertedPyramidStairsTerrainCfg
      if self.inverted
      else BoxPyramidStairsTerrainCfg
    )
    stairs = cls(
      proportion=self.proportion,
      size=self.size,
      step_height_range=self.step_height_range,
      step_width=float(rng.uniform(*self.tread_range)),
      platform_width=self.platform_width,
    )
    return stairs.function(difficulty, spec, rng)


def stairs_terrain_cfg(cfg: Go2StairsCfg) -> TerrainGeneratorCfg:
  """Curriculum grid: one column per sub-terrain, step height rising with the row."""
  stairs = dict(
    size=(cfg.tile_size, cfg.tile_size),
    step_height_range=cfg.step_height,
    tread_range=cfg.tread,
    platform_width=cfg.platform_width,
  )
  return TerrainGeneratorCfg(
    seed=cfg.seed,
    curriculum=True,
    size=(cfg.tile_size, cfg.tile_size),
    border_width=cfg.border_width,
    num_rows=cfg.num_rows,
    num_cols=3,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
      FLAT: BoxFlatTerrainCfg(proportion=cfg.flat_proportion),
      STAIRS_UP: RandomTreadPyramidStairsCfg(
        proportion=cfg.up_proportion, inverted=True, **stairs
      ),
      STAIRS_DOWN: RandomTreadPyramidStairsCfg(
        proportion=cfg.down_proportion, inverted=False, **stairs
      ),
    },
  )


class TerrainHeightMap:
  """Top surface of a box-built terrain on a regular grid.

  Cell ``(i, j)`` holds the height at ``lower + (i + 0.5, j + 0.5) * resolution``;
  ``height`` interpolates bilinearly and holds the edge value outside the grid.
  The lookup is pure tensor indexing: differentiable in the query point (through
  the interpolation weights) and safe inside ``torch.compile`` and CUDA graphs.
  """

  def __init__(
    self,
    heights: np.ndarray | torch.Tensor,
    lower: tuple[float, float],
    resolution: float,
    device: str | torch.device = "cpu",
  ):
    self.heights = torch.as_tensor(heights, dtype=torch.float32, device=device)
    self.lower = torch.tensor(lower, dtype=torch.float32, device=device)
    self.resolution = float(resolution)
    self.shape = tuple(self.heights.shape)

  @classmethod
  def from_model(
    cls,
    model: mujoco.MjModel,
    resolution: float,
    device: str | torch.device = "cpu",
  ) -> TerrainHeightMap:
    """Rasterize the static collision boxes of ``model`` (the terrain).

    A cell takes the highest box top over its centre. Boxes may turn about the
    vertical; any other static collision geom is refused, since its surface
    would be missing from the map.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    static = model.body_weldid[model.geom_bodyid] == 0
    collides = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    terrain = np.flatnonzero(static & collides)
    is_box = model.geom_type[terrain] == mujoco.mjtGeom.mjGEOM_BOX
    if not terrain.size or not is_box.all():
      kinds = sorted({int(t) for t in model.geom_type[terrain[~is_box]]})
      raise ValueError(f"terrain must be static boxes only; found geom types {kinds}")

    pos = data.geom_xpos[terrain]
    rot = data.geom_xmat[terrain].reshape(-1, 3, 3)
    size = model.geom_size[terrain]
    if not np.allclose(np.abs(rot[:, 2, 2]), 1.0, atol=1e-6):
      raise ValueError("terrain boxes may only turn about the vertical")
    top = pos[:, 2] + size[:, 2]
    half_xy = np.einsum("nij,nj->ni", np.abs(rot[:, :2, :2]), size[:, :2])
    lower = (pos[:, :2] - half_xy).min(axis=0)
    upper = (pos[:, :2] + half_xy).max(axis=0)
    shape = np.ceil((upper - lower) / resolution).astype(int)
    heights = np.full(shape, -np.inf, dtype=np.float32)
    eps = 1e-6
    for k in range(len(terrain)):
      # Cell centres inside the box's xy bounding rectangle.
      lo = np.ceil((pos[k, :2] - half_xy[k] - lower) / resolution - 0.5 - eps).astype(
        int
      )
      hi = np.floor((pos[k, :2] + half_xy[k] - lower) / resolution - 0.5 + eps).astype(
        int
      )
      lo, hi = np.maximum(lo, 0), np.minimum(hi, shape - 1)
      if (hi < lo).any():
        continue
      window = heights[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
      if np.allclose(np.abs(rot[k, 0, 0]), 1.0):  # axis-aligned: the whole rectangle
        np.maximum(window, top[k], out=window)
        continue
      ix = np.arange(lo[0], hi[0] + 1)
      iy = np.arange(lo[1], hi[1] + 1)
      centres = np.stack(np.meshgrid(ix, iy, indexing="ij"), -1)
      centres = lower + (centres + 0.5) * resolution - pos[k, :2]
      local = centres @ rot[k, :2, :2]  # world offset -> box frame
      inside = (np.abs(local) <= size[k, :2] + eps).all(-1)
      window[inside] = np.maximum(window[inside], top[k])
    uncovered = ~np.isfinite(heights)
    if uncovered.all():
      raise ValueError("no terrain cell is covered")
    heights[uncovered] = heights[~uncovered].min()
    return cls(heights, (float(lower[0]), float(lower[1])), resolution, device)

  def height(self, xy: torch.Tensor) -> torch.Tensor:
    """Ground height under world points ``xy`` (..., 2)."""
    nx, ny = self.shape
    g = (xy - self.lower) / self.resolution - 0.5
    g0 = torch.floor(g)
    frac = g - g0
    g0 = g0.long()
    ix0, iy0 = g0[..., 0], g0[..., 1]
    ix = (ix0.clamp(0, nx - 1), (ix0 + 1).clamp(0, nx - 1))
    iy = (iy0.clamp(0, ny - 1), (iy0 + 1).clamp(0, ny - 1))
    flat = self.heights.reshape(-1)
    fx, fy = frac[..., 0], frac[..., 1]
    h00, h10 = flat[ix[0] * ny + iy[0]], flat[ix[1] * ny + iy[0]]
    h01, h11 = flat[ix[0] * ny + iy[1]], flat[ix[1] * ny + iy[1]]
    return (1 - fx) * ((1 - fy) * h00 + fy * h01) + fx * ((1 - fy) * h10 + fy * h11)


def heightmap_for(env: ManagerBasedRlEnv, resolution: float) -> TerrainHeightMap:
  """The height map of ``env``'s terrain, built once per env and resolution."""
  cache = env.__dict__.setdefault("_go2_heightmaps", {})
  if resolution not in cache:
    cache[resolution] = TerrainHeightMap.from_model(
      env.sim.mj_model, resolution, device=env.device
    )
  return cache[resolution]


def scan_offsets(
  size: tuple[float, float], resolution: float, device: str | torch.device = "cpu"
) -> torch.Tensor:
  """Grid of scan points ``(P, 2)`` in the base's heading frame, x-major.

  The default 1.6 x 1.0 m at 0.1 m gives the usual 17 x 11 = 187 points.
  """
  nx, ny = (round(s / resolution) + 1 for s in size)
  x = torch.linspace(-size[0] / 2, size[0] / 2, nx)
  y = torch.linspace(-size[1] / 2, size[1] / 2, ny)
  grid = torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1)
  return grid.reshape(-1, 2).to(device)


def height_scan(
  heightmap: TerrainHeightMap,
  root_pos_w: torch.Tensor,
  root_quat_w: torch.Tensor,
  offsets: torch.Tensor,
  clip: float = 2.0,
) -> torch.Tensor:
  """Base height above the ground at each scan point, ``(..., P)``.

  The points turn with the base's heading only, so the scan stays level when
  the base pitches or rolls (mjlab's ``ray_alignment="yaw"``).
  """
  cos_h, sin_h = heading_cos_sin(root_quat_w)
  cos_h, sin_h = cos_h.unsqueeze(-1), sin_h.unsqueeze(-1)
  ox, oy = offsets[:, 0], offsets[:, 1]
  x = root_pos_w[..., 0:1] + cos_h * ox - sin_h * oy
  y = root_pos_w[..., 1:2] + sin_h * ox + cos_h * oy
  ground = heightmap.height(torch.stack([x, y], dim=-1))
  return (root_pos_w[..., 2:3] - ground).clamp(-clip, clip)


def num_scan_points(size: tuple[float, float], resolution: float) -> int:
  return math.prod(round(s / resolution) + 1 for s in size)

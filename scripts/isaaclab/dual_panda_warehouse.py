"""Warehouse geometry and region sampling for the independent dual-Panda demo."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ROOT / "scripts/inference/cfgs/start_goal_regions/EnvWarehouse-RobotPanda-regions.yaml"
SCENE = "DualPandaWarehouse"
BASE = dict(position=(0.0, 0.0, 0.07), size=(0.34, 0.34, 0.22))
MARGIN = 0.005
EXTENSION = 0.20
SIDE_PADDING = 0.035
ROBOT_DATA = ROOT / "mpd/torch_robotics/torch_robotics/data"
GRIPPER_URDF = "panda_arm_hand_fixed_gripper.urdf"


def rotation(layout, arm):
    w, x, y, z = layout.get(f"orientation_{arm}", (1.0, 0.0, 0.0, 0.0))
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def world_points(points, layout, arm):
    return points @ points.new_tensor(rotation(layout, arm)).T + points.new_tensor(layout[f"origin_{arm}"])


def box(name, geometry):
    return dict(geometry, name=name, type="box", group="fixed", orientation=[1.0, 0.0, 0.0, 0.0])


def warehouse_layout():
    import torch
    from torch_robotics.environments.env_warehouse import EnvWarehouseExtraObjectsV00
    from scripts.isaaclab.scene_payload import export_isaaclab_scene_payload

    source = EnvWarehouseExtraObjectsV00(
        precompute_sdf_obj_fixed=False,
        precompute_sdf_obj_extra=False,
        tensor_args=dict(device=torch.device("cpu"), dtype=torch.float32),
    )
    scene = export_isaaclab_scene_payload(source, include_boxes=True)
    scene["env_name"] = SCENE
    table = next(obj for obj in scene["obstacles"] if obj["name"] == "table_0_0")
    central = next(obj for obj in scene["obstacles"] if obj["name"] == "tableshelf-extraobjects_0_0")
    table_matrix = rotation({"orientation_t": table["orientation"]}, "t")
    axis = int(np.argmax(np.abs(table_matrix[0])))
    if not np.isclose(abs(table_matrix[0, axis]), 1.0):
        raise ValueError("Warehouse table axis does not align with the original robot's forward axis")
    table["size"][axis] += EXTENSION
    table["position"][0] += EXTENSION / 2
    # Mirror the original placement on the extended far edge.
    far_edge = table["position"][0] + table["size"][axis] / 2
    return dict(
        static_scene=scene,
        table_extension_m=EXTENSION,
        central_block=central["name"],
        central_x_faces_m=[
            central["position"][0] - central["size"][0] / 2,
            central["position"][0] + central["size"][0] / 2,
        ],
        origin_a=[far_edge, 0.0, 0.0],
        orientation_a=[0.0, 0.0, 0.0, 1.0],
        origin_b=[0.0, 0.0, 0.0],
        orientation_b=[1.0, 0.0, 0.0, 0.0],
        base_keepout=BASE,
    )


def environment(layout, arm, device, *, include_other_base=False):
    import torch
    from torch_robotics.environments.env_base import EnvBase
    from torch_robotics.environments.primitives import MultiBoxField, ObjectField

    args = dict(device=torch.device(device), dtype=torch.float32)
    if "static_scene" in layout:
        payload = layout["static_scene"]
        obstacles = list(payload["obstacles"])
        name = payload["env_name"]
    else:
        obstacles, name = [box("table", layout["table"])], "DualPandaDemo"
    if include_other_base:
        other = "a" if arm == "b" else "b"
        pedestal = layout["base_keepout"]
        center = np.asarray(layout[f"origin_{other}"]) + rotation(layout, other) @ pedestal["position"]
        obstacles.append(box("opposing_base", dict(position=center.tolist(), size=pedestal["size"])))

    origin = np.asarray(layout[f"origin_{arm}"])
    to_local = rotation(layout, arm).T
    objects = []
    for obstacle in obstacles:
        if obstacle["type"] != "box":
            raise ValueError("dual-Panda Warehouse expects box primitives")
        obj = ObjectField(
            [MultiBoxField(np.zeros((1, 3)), np.asarray([obstacle["size"]]), tensor_args=args)],
            obstacle["name"],
        )
        obj.set_position_orientation(
            pos=to_local @ (np.asarray(obstacle["position"]) - origin),
            ori=to_local @ rotation({"orientation_obj": obstacle["orientation"]}, "obj"),
        )
        objects.append(obj)
    env = EnvBase(
        limits=torch.tensor([[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]], **args),
        obj_fixed_list=objects,
        precompute_sdf_obj_fixed=False,
        precompute_sdf_obj_extra=False,
        tensor_args=args,
    )
    env.name = name
    return env


def make_collision(device, layout, arm, *, include_other_base=False):
    from scripts.spacetime_data.warehouse_world import WarehouseCollision
    from torch_robotics.robots.robot_base import RobotBase
    from torch_robotics.robots.robot_panda import RobotPanda
    from torch_robotics.torch_kinematics_tree.models.robots import DifferentiableFrankaPanda
    import yaml

    class DemoPanda(RobotPanda):
        def __init__(self, **kwargs):
            RobotBase.__init__(self, **kwargs)
            self.diff_panda = DifferentiableFrankaPanda(gripper=True, device=self.tensor_args["device"])

    env = environment(layout, arm, device, include_other_base=include_other_base)
    config = ROBOT_DATA / "configs/panda"
    spheres = yaml.safe_load((config / "panda_sphere_config.yaml").read_text())
    bounds = yaml.safe_load((config / "panda_parent_collision_bounds.yaml").read_text())
    # Enclose each open finger's collision mesh AABB in the panda_hand frame.
    hand = spheres["panda_hand"]
    hand[-2:] = [[0.0, -0.0532, 0.0854, 0.033], [0.0, 0.0532, 0.0854, 0.033]]
    for bound in bounds["parent_bounds"]["panda_hand"]:
        selected = np.asarray([hand[i] for i in bound["source_sphere_indices"]])
        bound["radius"] = max(
            bound["radius"],
            float(np.max(np.linalg.norm(selected[:, :3] - bound["center"], axis=-1) + selected[:, 3])) + 1e-6,
        )
    with TemporaryDirectory(prefix="dual-panda-gripper-") as tmp:
        spheres_path, bounds_path = Path(tmp) / "spheres.yaml", Path(tmp) / "bounds.yaml"
        spheres_path.write_text(yaml.safe_dump(spheres, sort_keys=False))
        bounds_path.write_text(yaml.safe_dump(bounds, sort_keys=False))
        robot = DemoPanda(
            urdf_robot_file=str(ROBOT_DATA / "urdf/robots/franka_description/robots" / GRIPPER_URDF),
            collision_spheres_file_path=spheres_path,
            collision_parent_bounds_file_path=bounds_path,
            joint_limits_file_path=config / "joint_limits.yaml",
            link_name_ee="panda_hand",
            tensor_args=env.tensor_args,
        )
    return WarehouseCollision(device, margin=MARGIN, environment=env, robot=robot)


def side_regions(layout, arm, regions):
    start = deepcopy(regions["start_regions"]["region_00"])
    goal = deepcopy(regions["goal_regions"]["region_00"])
    left, right = layout["central_x_faces_m"]
    max_reach = (left if arm == "b" else layout["origin_a"][0] - right) - SIDE_PADDING
    # Keep the original near region. The original far region lies across the
    # central block, so move its depth range to the near side of that block.
    goal["translation"]["x"] = [[max_reach - 0.025, max_reach]]
    # Use the common aisle at negative world y. Both intervals are subsets
    # of the original Warehouse lateral sampling region.
    goal["translation"]["y"] = [[-0.095, -0.045]] if arm == "b" else [[0.045, 0.095]]
    if arm == "b":
        # Keep the parked configuration closer to B's own edge of the table.
        start["translation"]["x"] = [[0.25, 0.32]]
    return start, goal


class RegionSampler:
    """Use Warehouse's original pose sampler and collision-filtered PyBullet IK."""

    def __init__(self, layout, arm, regions):
        from scripts.generate_data.generate_trajectories import GenerateDataOMPL

        self.collision = make_collision("cpu", layout, arm, include_other_base=arm == "b")
        self.start, self.goal = side_regions(layout, arm, regions)
        self.worker = GenerateDataOMPL(
            None,
            None,
            env_tr=self.collision.environment,
            robot_tr=self.collision.robot,
            min_distance_robot_env=0.02,
            tensor_args=self.collision.tensor_args,
        )

    def close(self):
        self.worker.pybullet_client.disconnect()

    def pose(self, region, previous=None):
        from scripts.generate_data.generate_trajectories import get_random_pose_from_region

        for _ in range(25):
            goal = get_random_pose_from_region(region)
            q = self.worker.pbompl_interface.get_state_not_in_collision(
                ee_pose_target=goal,
                max_tries=20,
                raise_error=False,
            )
            if q is None or (previous is not None and np.linalg.norm(q - np.asarray(previous)) < 0.6):
                continue
            if not self.collision.static_collision(np.asarray([q])).any():
                return list(map(float, q)), goal
        raise RuntimeError("Warehouse region IK could not obtain a collision-free state on the requested side")

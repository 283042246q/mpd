"""Train the Warehouse event-conditioned static model with a base-frame event tangent."""
from mpd.joint_training.warehouse_event import main

if __name__ == "__main__":
    main("static_tangent")

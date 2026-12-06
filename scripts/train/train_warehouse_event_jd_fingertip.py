"""Train the position-and-linear-velocity JD on the mixed fingertip event bank."""
from mpd.joint_training.warehouse_event import main

if __name__ == "__main__":
    main("jd", fingertip_jd=True)

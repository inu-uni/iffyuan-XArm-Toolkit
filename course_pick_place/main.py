"""固定相机抓放流程入口。"""

import argparse
import json
import os
from pathlib import Path

import cv2

from robot import check, perform, reset
from vision import select_point


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = json.load(f)
    if not config.get('api_key') and not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('请在配置文件填写 api_key，或设置 OPENAI_API_KEY 环境变量')
    for key in ('approach_offset_mm', 'cartesian_speed', 'joint_speed'):
        if config[key] is None:
            raise ValueError(f'请先填写配置 {key}')
    for key in ('pick_offset_mm', 'place_offset_mm'):
        if len(config[key]) != 3 or any(value is None for value in config[key]):
            raise ValueError(f'请先填写配置 {key} 的 X、Y、Z 偏移')
    from xarm.wrapper import XArmAPI
    from xarm_toolkit.env.realsense_env import RealsenseEnv

    camera = RealsenseEnv(serial=config['camera_serial'], mode='rgbd')
    arm = XArmAPI(config['robot_ip'], report_type='real')
    try:
        check(arm.motion_enable(True), '启用机械臂')
        check(arm.set_mode(0), '设置模式')
        check(arm.set_state(0), '设置状态')
        check(arm.set_gripper_mode(0), '设置夹爪模式')
        check(arm.set_gripper_enable(True), '启用夹爪')
        check(arm.set_gripper_position(840, wait=True, speed=5000), '打开夹爪')
        reset(arm, config)
        pick = select_point(camera, config['pick_prompt'], config, 'PICK')
        perform(arm, pick, config['pick_offset_mm'], 0, config)
        place = select_point(camera, config['place_prompt'], config, 'PLACE')
        perform(arm, place, config['place_offset_mm'], 840, config)
    finally:
        cv2.destroyAllWindows()
        arm.disconnect()


if __name__ == "__main__":
    main()

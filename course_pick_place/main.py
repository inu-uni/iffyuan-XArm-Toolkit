"""固定相机抓放流程入口。"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2

from robot import check, perform, reset
from vision import select_point

# 设备连接和固定相机标定参数
ROBOT_IP = '192.168.31.232'
CAMERA_SERIAL = 'f1271506'
CAMERA_TO_WORLD = [[1, 0, 0, 0.15], [0, -0.5, 0.8660254, -0.5], [0, -0.8660254, -0.5, 0.45], [0, 0, 0, 1]]
ARM_TO_WORLD = [[-1, 0, 0, 0.6], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]



def validate_motion_config(config):
    def number(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{name} 必须是有限数值')
        return value

    if number(config['cartesian_speed'], 'cartesian_speed') > 40:
        raise ValueError('cartesian_speed 不能高于 40')
    if number(config['joint_speed'], 'joint_speed') > 1:
        raise ValueError('joint_speed 不能高于 1')
    for key in ('pick_offset_mm', 'place_offset_mm'):
        offset = config[key]
        if not isinstance(offset, list) or len(offset) != 3:
            raise ValueError(f'{key} 必须包含 X、Y、Z 三个数值')
        x, y, z = [number(v, f'{key}[{i}]') for i, v in enumerate(offset)]
        if not (-100 <= x <= 100 and -100 <= y <= 100):
            raise ValueError(f'{key} 的 X、Y 必须在 -100 到 100 mm 之间')
        if z < -50:
            raise ValueError(f'{key} 的 Z 不能低于 -50 mm')
    if not -100 <= number(config['approach_offset_mm'], 'approach_offset_mm') <= 100:
        raise ValueError('approach_offset_mm 必须在 -100 到 100 mm 之间')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as f:
        config = json.load(f)
    config['camera_to_world'] = CAMERA_TO_WORLD
    config['arm_to_world'] = ARM_TO_WORLD
    if not config.get('api_key') and not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('请在配置文件填写 api_key，或设置 OPENAI_API_KEY 环境变量')
    validate_motion_config(config)
    from xarm.wrapper import XArmAPI
    from xarm_toolkit.env.realsense_env import RealsenseEnv

    camera = RealsenseEnv(serial=CAMERA_SERIAL, mode='rgbd')
    arm = XArmAPI(ROBOT_IP, report_type='real')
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

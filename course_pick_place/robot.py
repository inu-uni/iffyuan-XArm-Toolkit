"""机械臂动作：参考新版环境及其厂商 SDK。"""

import math
import time


def check(code, action):
    if code != 0:
        raise RuntimeError(f'{action} 失败，返回码 {code}')


def reset(arm, config):
    joints = [0, 0, -math.pi / 2, 0, math.pi / 2, math.pi / 2, 0]
    check(arm.set_servo_angle(angle=joints, speed=config['joint_speed'], is_radian=True, wait=True), '复位')
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        code, actual = arm.get_servo_angle(is_radian=True)
        check(code, '读取关节位置')
        errors = [abs(math.atan2(math.sin(a - b), math.cos(a - b)))
                  for a, b in zip(actual[:6], joints[:6])]
        if max(errors) < 0.02:
            return
        time.sleep(0.1)
    raise RuntimeError('机械臂复位后未到达目标关节位置')


def move(arm, xyz, config):
    code, pose = arm.get_position(is_radian=True)
    check(code, '读取位置')
    check(arm.set_position(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]),
                           roll=pose[3], pitch=pose[4], yaw=pose[5],
                           speed=config['cartesian_speed'], is_radian=True, wait=True), '移动')


def perform(arm, point, offset, grip, config):
    target = point.copy() + offset
    code, pose = arm.get_position(is_radian=True)
    check(code, '读取位置')
    horizontal = [target[0], target[1], pose[2]]
    above = [target[0], target[1], pose[2] + config['approach_offset_mm']]
    print('法兰目标位置 mm:', target, '水平到达位置 mm:', horizontal, '偏移后位置 mm:', above)
    if input('输入 y 执行，其他任意输入退出：').strip().lower() != 'y':
        raise KeyboardInterrupt
    move(arm, horizontal, config)
    if config['approach_offset_mm'] != 0:
        move(arm, above, config)
    move(arm, target, config)
    check(arm.set_gripper_position(grip, wait=True, speed=5000), '夹爪')
    move(arm, above, config)
    reset(arm, config)

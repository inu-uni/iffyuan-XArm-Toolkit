"""视觉模型打点、图像确认与相机坐标转换。"""

import base64
import json
import os
import time
from urllib.request import Request, urlopen

import cv2
import numpy as np

def locate(image, instruction, config):
    _, encoded = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    data_url = 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii')
    height, width = image.shape[:2]
    payload = {
        'model': config['model'],
        'messages': [{'role': 'system', 'content': config['system_prompt']},
                     {'role': 'user', 'content': [
            {'type': 'text', 'text': instruction},
            {'type': 'image_url', 'image_url': {'url': data_url}},
        ]}],
    }
    request = Request(config['api_base_url'].rstrip('/') + '/chat/completions',
                      data=json.dumps(payload).encode('utf-8'),
                      headers={'Authorization': 'Bearer ' + (config.get('api_key') or os.environ['OPENAI_API_KEY']),
                               'Content-Type': 'application/json'})
    print('正在请求视觉模型，请稍候……')
    with urlopen(request, timeout=120) as response:
        result = json.load(response)['choices'][0]['message']['content']
    raw_result = result
    result = result.strip()
    try:
        point = json.loads(result)
    except json.JSONDecodeError as exc:
        print('模型原始回复（解析失败）：', repr(raw_result))
        raise ValueError('模型回复不是有效 JSON，请检查上方原始回复') from exc
    x, y = float(point['x']), float(point['y'])
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError(f'模型返回的归一化坐标超出范围: {point}')
    return round(x * (width - 1) / 1000), round(y * (height - 1) / 1000)


def select_point(camera, instruction, config, stage):
    while True:
        # 持续取帧，清除运动期间相机缓存的画面。
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            camera.step()
        obs = camera.step()
        image = np.asarray(obs['rgbd'].color)
        depth = np.asarray(obs['rgbd'].depth)
        u, v = locate(image, instruction, config)
        if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
            print('点超出图像范围，请重新打点。')
            continue
        marked = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.circle(marked, (u, v), 6, (0, 0, 255), -1)
        panel = np.zeros((72, marked.shape[1], 3), dtype=np.uint8)
        cv2.putText(panel, f'Red dot: {stage} point', (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, 'Y: execute   R: retry   Q: quit', (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        display = np.vstack((marked, panel))
        cv2.namedWindow('Confirm target', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Confirm target', 1280, 960)
        cv2.imshow('Confirm target', display)
        while True:
            key = cv2.waitKey(0) & 0xff
            if key in (ord('y'), ord('r'), ord('q')):
                break
        cv2.destroyAllWindows()
        if key == ord('q'):
            raise KeyboardInterrupt
        if key != ord('y'):
            continue
        d = float(depth[v, u])
        if d <= 0:
            print('该点没有有效深度，请重新打点。')
            continue
        k = obs['intrinsic_matrix']
        z = d / obs['depth_scale']
        camera_point = np.array([(u - k[0, 2]) * z / k[0, 0],
                                 (v - k[1, 2]) * z / k[1, 1], z, 1])
        arm_point = np.linalg.inv(np.array(config['arm_to_world'])) @ np.array(config['camera_to_world']) @ camera_point
        return arm_point[:3] * 1000


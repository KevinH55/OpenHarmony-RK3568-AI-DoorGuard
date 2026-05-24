import socket
import struct
import json
import os
import sys

BOARD_IP = "127.0.0.1"  # 开发板IP
PORT = 8888

def send_photo(image_path):
    if not os.path.exists(image_path):
        print("文件不存在")
        return

    with open(image_path, "rb") as f:
        data = f.read()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((BOARD_IP, PORT))
        # 发送长度
        s.sendall(struct.pack('>I', len(data)))
        # 发送数据
        s.sendall(data)
        
        # 接收结果
        res = s.recv(1024).decode()
        result = json.loads(res)
        
        print("\n" + "="*30)
        if result['status'] == 'success':
            print(f"识别结果: 【 {result['name']} 】")
            print(f"置信度: {result['sim']}")
            print("状态: 允许通过 [√]")
        elif result['status'] == 'unknown':
            print(f"识别结果: 陌生人")
            print(f"最高相似度: {result['sim']}")
            print("状态: 禁止进入 [X]")
        else:
            print("未检测到人脸")
        print("="*30 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python client.py <图片路径>")
    else:
        send_photo(sys.argv[1])

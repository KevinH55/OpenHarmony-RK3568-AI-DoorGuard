import os
import random
import shutil

# --- 配置路径 ---
LFW_DIR = "./lfw"  # 你的 LFW 数据集根目录
POS_DIR = "./positive_pairs"
NEG_DIR = "./negative_pairs"

# --- 设置测试集数量 ---
NUM_PAIRS = 500  # 正负样本各 500 对，总计 1000 次测试

def main():
    # 每次运行前清空旧文件夹，防止数据残留混淆
    if os.path.exists(POS_DIR): shutil.rmtree(POS_DIR)
    if os.path.exists(NEG_DIR): shutil.rmtree(NEG_DIR)
    os.makedirs(POS_DIR, exist_ok=True)
    os.makedirs(NEG_DIR, exist_ok=True)

    # 1. 获取所有包含图片的文件夹
    all_people = [d for d in os.listdir(LFW_DIR) if os.path.isdir(os.path.join(LFW_DIR, d))]
    
    # 过滤出至少有2张照片的人（用于正样本）
    multi_img_people = []
    for p in all_people:
        # 加上 .jpg 过滤，防止读到 thumbs.db 等系统隐藏文件报错
        imgs = [f for f in os.listdir(os.path.join(LFW_DIR, p)) if f.endswith('.jpg')]
        if len(imgs) >= 2:
            multi_img_people.append(p)

    print(f"LFW 总人数: {len(all_people)}, 有多张照片的人数: {len(multi_img_people)}")
    
    # 校验数量是否越界
    actual_pos_pairs = min(NUM_PAIRS, len(multi_img_people))

    # 2. 生成正样本 (同一个人)
    print(f"正在生成 {actual_pos_pairs} 对正样本...")
    pos_samples = random.sample(multi_img_people, actual_pos_pairs)
    for i, person in enumerate(pos_samples):
        imgs = [f for f in os.listdir(os.path.join(LFW_DIR, person)) if f.endswith('.jpg')]
        img1, img2 = random.sample(imgs, 2) # 随机挑两张
        
        src1 = os.path.join(LFW_DIR, person, img1)
        src2 = os.path.join(LFW_DIR, person, img2)
        
        shutil.copy(src1, os.path.join(POS_DIR, f"p{i+1}_a.jpg"))
        shutil.copy(src2, os.path.join(POS_DIR, f"p{i+1}_b.jpg"))

    # 3. 生成负样本 (不同人)
    print(f"正在生成 {NUM_PAIRS} 对负样本...")
    for i in range(NUM_PAIRS):
        person1, person2 = random.sample(all_people, 2) # 随机挑两个人
        img1 = [f for f in os.listdir(os.path.join(LFW_DIR, person1)) if f.endswith('.jpg')][0]
        img2 = [f for f in os.listdir(os.path.join(LFW_DIR, person2)) if f.endswith('.jpg')][0]
        
        src1 = os.path.join(LFW_DIR, person1, img1)
        src2 = os.path.join(LFW_DIR, person2, img2)
        
        shutil.copy(src1, os.path.join(NEG_DIR, f"n{i+1}_a.jpg"))
        shutil.copy(src2, os.path.join(NEG_DIR, f"n{i+1}_b.jpg"))

    print(f"生成完毕！共计 {actual_pos_pairs + NUM_PAIRS} 对测试样本。")

if __name__ == "__main__":
    main()
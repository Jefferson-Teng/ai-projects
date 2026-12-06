import cv2    #此版本 best and final.
import mediapipe as mp
import os

# ================= 1. 屏蔽底层日志 =================
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_LOGGING_LEVEL'] = '3'

# ================= 2. 初始化模型 =================
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

# ================= 3. 打开摄像头 =================
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False

    pose_results = pose.process(image_rgb)
    hand_results = hands.process(image_rgb)

    image_rgb.flags.writeable = True

    # ================= 4. 【优化版坐标统一】用距离匹配代替标签匹配 =================
    if pose_results.pose_landmarks and hand_results.multi_hand_landmarks:
        # 获取身体模型计算出的左右手腕坐标
        pose_lw = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_WRIST]
        pose_rw = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_WRIST]

        # 遍历手部模型识别出的每一只手
        for hand_landmarks in hand_results.multi_hand_landmarks:
            hand_wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]

            # 计算这只手离身体的左手腕近，还是右手腕近（算欧式距离的平方，省去开根号）
            dist_l = (hand_wrist.x - pose_lw.x) ** 2 + (hand_wrist.y - pose_lw.y) ** 2
            dist_r = (hand_wrist.x - pose_rw.x) ** 2 + (hand_wrist.y - pose_rw.y) ** 2

            # 设置一个容忍度阈值（0.05代表画面宽度的5%），只有距离足够近才“吸”过去
            if dist_l < 0.05 and dist_l < dist_r:
                pose_lw.x = hand_wrist.x
                pose_lw.y = hand_wrist.y
            elif dist_r < 0.05 and dist_r < dist_l:
                pose_rw.x = hand_wrist.x
                pose_rw.y = hand_wrist.y

    # ================= 5. 绘制身体骨骼 =================
    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2)
        )

    # ================= 6. 绘制精细化手部骨骼 =================
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
            )

    cv2.imshow('Clean Tracking', image)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
hands.close()

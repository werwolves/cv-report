import cv2  
import torch
from PIL import Image
from models.model import Net
import torchvision.transforms as transforms
import time

def pil2tensor(pil_img):
    return transforms.Compose([transforms.ToTensor()])(pil_img)[None,]

# 创建一个VideoCapture对象，参数0表示使用默认摄像头  
cap = cv2.VideoCapture(0)  
  
# 检查摄像头是否成功打开  
if not cap.isOpened():  
    print("Error opening video stream or file")  
    exit()  

net = Net()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net.load_state_dict(torch.load('./mnist-epoch-1-acc-0.9869.pth'))


net.eval()

  
while True:  
    # 逐帧捕获  
    ret, dis_frame = cap.read()  
    if not ret:  
        print("Can't receive frame (stream end?). Exiting ...")  
        break  
    
    dis_frame = cv2.cvtColor(dis_frame, cv2.COLOR_BGR2GRAY)
    dis_frame_w, dis_frame_h = dis_frame.shape[:2]
    # _, dis_frame = cv2.threshold(dis_frame, 1, 255, cv2.THRESH_BINARY)  
    _,dis_frame = cv2.threshold(dis_frame, 127, 255, cv2.THRESH_OTSU|cv2.THRESH_BINARY_INV)
    print(f'dis_frame_shape:{dis_frame.shape}')

    frame = cv2.resize(dis_frame[:,:,None],(28,28))
    # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dis_frame = cv2.resize(frame,(dis_frame_h,dis_frame_w))


    image = Image.fromarray(frame)
    

    input_tensor = pil2tensor(image)
    with torch.no_grad():
        pred = net(input_tensor)
    # torch.nn.s
    pred = torch.max(pred,1)
    print(f'pred:{pred}')
    # 显示结果帧  
    cv2.imshow('frame', dis_frame)  
    # time.sleep(0.5)





  
    # 如果按下'q'键，则退出循环  
    if cv2.waitKey(1) & 0xFF == ord('q'):  
        break  
  
# 完成后，释放捕获器和窗口  
cap.release()  
cv2.destroyAllWindows()
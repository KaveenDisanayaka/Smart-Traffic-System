import cv2
from ultralytics import YOLO

# Load the ML model
model = YOLO('yolov8n.pt')


# Web cam eke id eka denna, danata video ekaka path ekak deela thiyenne
#mekedi mehema direct video eka source eka widiyata dunnata , camera ekata prathiwirudda lane ekA PENAWANAM e pena tika crop karala passe source ekata denna
Source1 = cv2.VideoCapture(r"E:\Download\videoplayback.mp4")

while Source1.isOpened():
    success, frame = Source1.read()

    if success:
        #video eke frame ekin eka model ekata yawanawa
        result = model.track(frame, persist=True,classes=[1,2, 3, 4, 5, 7])
        vehicle_count = 0
        # paare wahana thiyenawada kiyala check karanawwa
        if result[0].boxes is not None and len(result[0].boxes) > 0:
            boxes = result[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = result[0].boxes.id.cpu().numpy().astype(int)
            vehicle_count=len(ids)

            for box, id in zip(boxes, ids):
                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1) #wahane detect karana box eke properties
                label = f"Vehicle {id}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255),1)#wahana wala lable eke properties
                
                #wahana count eka pennana box eke properties
                cv2.rectangle(frame, (20, 20), (250, 70), (0, 0, 0), -1)
                cv2.putText(frame, f"Total Vehicles: {vehicle_count}", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


        cv2.imshow("Detected", frame)
        
        # Frame dekak athara time durattion eka ms walin  q key eka ebuwama window eka close wenawa
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        
        break

Source1.release()
cv2.destroyAllWindows()



#meke thawa speed eka hadana calculation eka thiyenawa, ekth karala me code ekema copy ekak ganna oni camera 2 ekata eke variable names wenas karala cam deke comparison ekak karala logic eka esp board ekata denna
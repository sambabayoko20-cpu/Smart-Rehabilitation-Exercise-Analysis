
import cv2

# Open the default webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Cannot access the webcam.")
    exit()

print("Webcam started successfully!")
print("Press Q to close the window.")

while True:
    success, frame = camera.read()

    if not success:
        print("ERROR: Cannot read camera frame.")
        break

    # Display the webcam image
    cv2.imshow("Graduation Project - Webcam Test", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Webcam test completed.")

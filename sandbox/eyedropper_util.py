import cv2


def main():
    cap = cv2.VideoCapture(1)
    hsv = None

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDBLCLK and 0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]:
            h, s, v = hsv[y, x]  # row first, then column
            print(f"x={x} y={y}  H={h} S={s} V={v}")

    cv2.namedWindow("image")
    cv2.setMouseCallback("image", on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        cv2.imshow("image", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

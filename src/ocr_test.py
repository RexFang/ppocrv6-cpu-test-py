
from paddleocr import PaddleOCR
import paddle

def main():
    print("PaddlePaddle:", paddle.__version__)
    print("运行设备:", paddle.device.get_device())

    # 初始化 PP-OCRv6 Small
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_small_det",
        text_recognition_model_name="PP-OCRv6_small_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
    )

    # 测试图片
    # image_path = r"C:\Users\Administrator\Downloads\images\下载_02.png"
    image_path = r"images/下载.jpg"

    # 执行 OCR
    results = ocr.predict(image_path)

    # 输出结果
    for result in results:
        result.print()
        result.save_to_json("output")
        result.save_to_img("output")

    print("OCR 识别完成！")


if __name__ == "__main__":
    main()

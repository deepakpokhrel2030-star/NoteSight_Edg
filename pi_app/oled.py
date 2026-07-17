"""Small SSD1306 OLED wrapper for NoteSight Edg.

The application still runs without OLED libraries installed; messages are printed
to the terminal instead.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DisplayMessage:
    predicted_class: str
    confidence: float
    tier: str
    wording: str


class OledDisplay:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.device = None
        self.image = None
        self.draw = None
        self.font = None

        if not enabled:
            return

        try:
            from PIL import Image, ImageDraw, ImageFont
            import adafruit_ssd1306
            import board
            import busio

            i2c = busio.I2C(board.SCL, board.SDA)
            self.device = adafruit_ssd1306.SSD1306_I2C(128, 64, i2c)
            self.device.fill(0)
            self.device.show()
            self.image = Image.new("1", (128, 64))
            self.draw = ImageDraw.Draw(self.image)
            self.font = ImageFont.load_default()
        except Exception as exc:
            self.enabled = False
            print(f"OLED unavailable, falling back to terminal output: {exc}")

    def show_text(self, lines: list[str]) -> None:
        if not self.enabled or self.device is None:
            print(" | ".join(lines))
            return

        self.draw.rectangle((0, 0, 128, 64), outline=0, fill=0)
        for row, line in enumerate(lines[:5]):
            self.draw.text((0, row * 12), line[:21], font=self.font, fill=255)
        self.device.image(self.image)
        self.device.show()

    def show_prediction(self, message: DisplayMessage) -> None:
        confidence_pct = f"{message.confidence * 100:.1f}%"
        self.show_text(
            [
                "NoteSight Edg",
                message.predicted_class,
                confidence_pct,
                message.tier,
                message.wording,
            ]
        )

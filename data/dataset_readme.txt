Dataset purpose:
Multi-currency banknote denomination recognition for the CW2 EdgeVision project.

Classes:
GBP 5, 10, 20, 50; EUR 5, 10, 20; USD 1, 5, 10.

Image source:
Best available online sources found for each currency: Bank of England King Charles front/back images for GBP, Wikimedia Commons euro bill images cropped to one note, and the Kaggle USD Bill Classification Dataset for USD. Generated images contain one visible banknote per frame.

Collection limitation:
This is an online-derived augmented dataset because local photography was not performed. It is weaker than the preferred Raspberry Pi/smartphone collection method and should be declared as shared/online data. Some classes derive from fewer original source images than others.

Recognition limitation:
The images support denomination recognition and visual consistency screening only. They do not provide UV, magnetic, tactile, substrate, or counterfeit authentication evidence.

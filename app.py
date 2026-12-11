import streamlit as st
import numpy as np
import cv2
from PIL import Image
from deepface import DeepFace
import tempfile, os
import time

st.header("AI FACE VERIFICATION")
st.write("comparing between two faces")

right,left=st.columns(2)
img1=right.file_uploader("Upload The First Image ",['jpg','png','jpeg','webp'])
img2=left.file_uploader("Upload The Second Image ",['jpg','png','jpeg','webp'])

if not (img1 and img2):
    st.warning("please Upload The images To Start The Process")
else :
    image1=Image.open(img1)
    right.image(image1,caption='First Image')
    image2=Image.open(img2)
    left.image(image2,caption='Second Image')
    np_img1=np.array(image1)
    np_img2=np.array(image2)
    np_image1=cv2.cvtColor(np_img1,cv2.COLOR_RGB2BGR)
    np_image2=cv2.cvtColor(np_img2,cv2.COLOR_RGB2BGR)
    if st.button('Vefriy'):
        try:
            start_time = time.time()
            r=DeepFace.verify(np_image1,np_image2,model_name="Facenet",detector_backend="opencv",enforce_detection=True)
            end_time = time.time()
            result = "Matched" if r['verified'] else "Not Matched"
            report =f"""
                AI FACE VERFICATION REPORT
                Result :{result}
                Distance :{r['distance']}
                Threshold :{r['threshold']}
                Verified :{r['verified']}
                Processing Time :{end_time-start_time:.2f}
                Model :Facenet
                """
            
            st.header("verfication result")

            if r['verified']:
                st.success("Matched ✅")

                
            else:
                st.error('Not Matched')

            st.info(f"Processing Time : {end_time-start_time:.2f} Sec")
            st.write(f"Distance : {r['distance']} ")
            st.info(f"Threshold : {r['threshold']} ")
            st.info(f"Verified : {r['verified']} ")

            st.download_button(label="Download Report",file_name='AI FACE VERFICATION REPORT.txt',data=report,mime='text/plain')

        except Exception as e:
            st.error(f"error:{e}")











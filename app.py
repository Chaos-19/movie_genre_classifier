from fastai.vision.widgets import *
import gradio as gr


learn = load_learner('model.pkl')

categories = learn.dls.vocab

def classify_image(img):
    pred,pred_idx,probs = learn.predict(img)
    return dict(zip(categories, map(float,probs)))

image = gr.Image(width=192, height=192)
label = gr.Label()
examples = ['images.jfif']

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label, examples=examples)
intf.launch(inline=False)
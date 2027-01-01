import { loadModel } from './inference.js';

let predict;
self.onmessage = async ({data}) => {
  try {
    if (!predict) predict = await loadModel('./model.onnx', progress => postMessage({progress}));
    postMessage({running:true});
    postMessage(await predict(data));
  } catch (error) {
    postMessage({error:String(error)});
  }
};

/* Reproject the live image to the drawing grid. Run the neural network only at bridge scale. */
let session;
async function network(){
 if(!session){
  session=(async()=>{
   importScripts('sr/ort.wasm.min.js');
   ort.env.wasm.wasmPaths=new URL('sr/',self.location.href).href;
   ort.env.wasm.numThreads=1;
   ort.env.logLevel='error';
   return ort.InferenceSession.create('sr/fsrcnn-2x.onnx',{executionProviders:['wasm']});
  })().catch(err=>{session=null;throw err;});
 }
 return session;
}
function canvas(w,h){
 const surface=new OffscreenCanvas(w,h);
 return surface.getContext('2d',{willReadFrequently:true});
}
async function register(blob,grid){
 const {w,h,uv}=grid;
 const image=await createImageBitmap(blob);
 if(image.width!==w||image.height!==h){image.close();throw Error('卫片尺寸与配准范围不符');}
 const ctx=canvas(w,h);ctx.drawImage(image,0,0);image.close();
 const src=ctx.getImageData(0,0,w,h).data;
 const dst=new ImageData(w,h);
 for(let y=0;y<h;y++){
  const v=y*4/(h-1),row=Math.min(3,Math.floor(v)),f=v-row;
  for(let cell=0;cell<4;cell++){
   const j=2*(5*row+cell),begin=Math.ceil(cell*(w-1)/4),end=cell===3?w:Math.ceil((cell+1)*(w-1)/4);
   const ax=uv[j]*(1-f)+uv[j+10]*f,ay=uv[j+1]*(1-f)+uv[j+11]*f;
   const dx=(uv[j+2]*(1-f)+uv[j+12]*f-ax)*4/(w-1),dy=(uv[j+3]*(1-f)+uv[j+13]*f-ay)*4/(w-1);
   for(let x=begin;x<end;x++){
    const t=x-cell*(w-1)/4;
    const sx=Math.max(0,Math.min(w-1.00001,ax+dx*t)),sy=Math.max(0,Math.min(h-1.00001,ay+dy*t));
    const ix=Math.floor(sx),iy=Math.floor(sy),fx=sx-ix,fy=sy-iy,p=(iy*w+ix)*4,q=p+w*4,o=(y*w+x)*4;
    for(let c=0;c<3;c++)dst.data[o+c]=(1-fy)*((1-fx)*src[p+c]+fx*src[p+4+c])+fy*((1-fx)*src[q+c]+fx*src[q+4+c]);
    dst.data[o+3]=255;
   }
  }
 }
 return dst;
}
async function infer(image,margin){
 const net=await network(),{width:w,height:h,data}=image;
 const y=new Float32Array(w*h);
 for(let i=0;i<y.length;i++)y[i]=Math.round(.299*data[i*4]+.587*data[i*4+1]+.114*data[i*4+2])/255;
 const inner=w-2*margin,rows=h-2*margin,ctx=canvas(2*inner,2*rows);
 const base=canvas(w,h);base.putImageData(image,0,0);
 ctx.imageSmoothingQuality='low';ctx.drawImage(base.canvas,margin,margin,inner,rows,0,0,2*inner,2*rows);
 const output=ctx.getImageData(0,0,2*inner,2*rows);
 // The receptive field extends six input pixels. Overlap adjacent strips
 // before cropping, so they agree with inference on the entire image.
 for(let start=margin;start<h-margin;start+=72){
  const stop=Math.min(start+72,h-margin),first=Math.max(0,start-8),last=Math.min(h,stop+8),size=(last-first)*w;
  const input=new ort.Tensor('float32',y.subarray(first*w,last*w),[1,1,last-first,w]);
  const result=await net.run({Y:input}),tensor=result.conv8,planes=tensor.data;
  for(let row=start;row<stop;row++)for(let col=margin;col<w-margin;col++)for(let sub=0;sub<4;sub++){
   const dst=((2*(row-margin)+(sub>>1))*2*inner+2*(col-margin)+(sub&1))*4;
   const r=output.data[dst],g=output.data[dst+1],b=output.data[dst+2];
   const delta=255*planes[(row-first)*w+col+sub*size]-(.299*r+.587*g+.114*b);
   output.data[dst]=r+delta;output.data[dst+1]=g+delta;output.data[dst+2]=b+delta;
  }
  tensor.dispose();input.dispose();
 }
 ctx.putImageData(output,0,0);return ctx;
}
async function process(data){
 const registered=await register(data.blob,data.grid),{margin,w,h}=data.grid;
 const result=data.ai?await infer(registered,margin):canvas(w-2*margin,h-2*margin);
 if(!data.ai)result.putImageData(registered,-margin,-margin);
 if(data.pixels)return result.getImageData(0,0,result.canvas.width,result.canvas.height).data;
 return result.canvas.convertToBlob({type:'image/jpeg',quality:.96});
}
self.onmessage=async({data})=>{
 try{self.postMessage({id:data.id,result:await process(data)});}
 catch(e){self.postMessage({id:data.id,error:String(e.message||e)});}
};

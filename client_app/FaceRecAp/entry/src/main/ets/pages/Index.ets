import { socket } from '@kit.NetworkKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { buffer } from '@kit.ArkTS';
import { camera } from '@kit.CameraKit';
import { image } from '@kit.ImageKit';
import { abilityAccessCtrl, common } from '@kit.AbilityKit';

// 1. 定义识别结果接口
interface FaceResponse {
  status: string;
  name?: string;
  sim?: number;
}

// 2. 定义测试集项接口
interface TestItem {
  id: number;
  label: string;
  fileName: string;
}

@Entry
@Component
struct Index {
  // --- 核心状态变量 ---
  @State serverIp: string = "127.0.0.1"; // 默认后台IP
  @State isRunning: boolean = false;
  @State isCameraMode: boolean = true;
  @State currentImgRes: Resource | undefined = undefined;

  // --- 考勤机 UI 专属状态 ---
  @State showResultDialog: boolean = false; // 是否显示结果弹窗
  @State resultName: string = "";           // 识别出的人名
  @State isSuccess: boolean = false;        // 识别是否成功
  @State resultMessage: string = "";        // 提示信息 (如相似度)
  @State showTestPanel: boolean = false;    // 是否显示隐藏的测试面板
  private clickCount: number = 0;           // 记录标题点击次数(用于触发后门)

  // --- 相机相关变量 ---
  private xComponentController: XComponentController = new XComponentController();
  private cameraInput: camera.CameraInput | undefined = undefined;
  private previewOutput: camera.PreviewOutput | undefined = undefined;
  private photoOutput: camera.PhotoOutput | undefined = undefined;
  private session: camera.PhotoSession | undefined = undefined;

  // --- 静态测试集 (毕设演示备用) ---
  private readonly testSet: TestItem[] =[
    { id: 1, label: "Abdullah1", fileName: "Abdullah_1.jpg" },
    { id: 2, label: "Abdullah2", fileName: "Abdullah_2.jpg" },
    { id: 3, label: "Eckhart", fileName: "Eckhart_1.jpg" },
    { id: 4, label: "Gue", fileName: "Gue_1.jpg" },
    { id: 5, label: "Pei1", fileName: "Pei_1.jpg" },
    { id: 6, label: "Pei2", fileName: "Pei_2.jpg" }
  ];

  async aboutToAppear() {
    await this.requestPermissions();
  }

  // 动态权限申请
  async requestPermissions() {
    let atManager = abilityAccessCtrl.createAtManager();
    let context = getContext(this) as common.UIAbilityContext;
    try {
      await atManager.requestPermissionsFromUser(context,[
        'ohos.permission.CAMERA',
        'ohos.permission.READ_IMAGEVIDEO',
        'ohos.permission.WRITE_IMAGEVIDEO'
      ]);
    } catch (err) {
      console.error('权限拒绝');
    }
  }

  // --- 相机核心逻辑 ---
  async initCamera(surfaceId: string) {
    try {
      let cameraManager = camera.getCameraManager(getContext(this));
      let cameras = cameraManager.getSupportedCameras();
      if (cameras.length === 0) return;

      let device = cameras[cameras.length - 1]; // 优先选外接USB
      this.cameraInput = cameraManager.createCameraInput(device);
      await this.cameraInput.open();

      let capability = cameraManager.getSupportedOutputCapability(device, camera.SceneMode.NORMAL_PHOTO);

      // 智能选择 640x480 分辨率
      let targetProfile = capability.previewProfiles[0];
      for (let i = 0; i < capability.previewProfiles.length; i++) {
        if (capability.previewProfiles[i].size.width === 640 && capability.previewProfiles[i].size.height === 480) {
          targetProfile = capability.previewProfiles[i];
          break;
        }
      }

      let photoProfile = capability.photoProfiles[0];
      for (let i = 0; i < capability.photoProfiles.length; i++) {
        if (capability.photoProfiles[i].size.width === 640 && capability.photoProfiles[i].size.height === 480) {
          photoProfile = capability.photoProfiles[i];
          break;
        }
      }

      this.previewOutput = cameraManager.createPreviewOutput(targetProfile, surfaceId);
      this.photoOutput = cameraManager.createPhotoOutput(photoProfile);

      this.photoOutput.on('photoAvailable', (err: BusinessError, photo: camera.Photo) => {
        if (err) { this.isRunning = false; return; }
        photo.main.getComponent(image.ComponentType.JPEG, (errCode: BusinessError, component: image.Component) => {
          if (!errCode && component && component.byteBuffer) {
            this.sendImageBuffer(component.byteBuffer);
          } else {
            this.showToast(false, "未知", "提取图像失败");
          }
          photo.release();
        });
      });

      this.session = cameraManager.createSession(camera.SceneMode.NORMAL_PHOTO) as camera.PhotoSession;
      this.session.beginConfig();
      this.session.addInput(this.cameraInput);
      this.session.addOutput(this.previewOutput);
      this.session.addOutput(this.photoOutput);
      await this.session.commitConfig();
      await this.session.start();

    } catch (e) {
      console.error(`相机初始化异常: ${JSON.stringify(e)}`);
    }
  }

  // 触发拍照
  async captureAndRecognize() {
    if (this.isRunning || !this.photoOutput) return;
    this.isRunning = true;
    try {
      let settings: camera.PhotoCaptureSetting = {
        quality: camera.QualityLevel.QUALITY_LEVEL_MEDIUM, // 改为中等质量，加快速度
        rotation: camera.ImageRotation.ROTATION_0
      };
      await this.photoOutput.capture(settings);
    } catch (e) {
      this.showToast(false, "错误", "拍照失败");
      this.isRunning = false;
    }
  }

  // --- TCP 传输核心逻辑 ---
  async sendImageBuffer(bufferData: ArrayBuffer) {
    try {
      let tcp = socket.constructTCPSocketInstance();
      await tcp.connect({
        address: { address: this.serverIp, port: 8888, family: 1 },
        timeout: 5000
      });

      let dataLen = bufferData.byteLength;
      let packet = new Uint8Array(4 + dataLen);
      packet[0] = (dataLen >> 24) & 0xFF;
      packet[1] = (dataLen >> 16) & 0xFF;
      packet[2] = (dataLen >> 8) & 0xFF;
      packet[3] = dataLen & 0xFF;
      packet.set(new Uint8Array(bufferData), 4);

      tcp.on('message', (msg: socket.SocketMessageInfo) => {
        const resStr = buffer.from(msg.message).toString('utf-8');
        try {
          const resObj = JSON.parse(resStr) as FaceResponse;
          if (resObj.status === 'success') {
            this.showToast(true, resObj.name || "未知", `相似度: ${resObj.sim?.toFixed(3)}`);
          } else {
            this.showToast(false, "未授权人员", "拒绝访问");
          }
        } catch (parseError) {
          this.showToast(false, "错误", "解析失败");
        }
        tcp.close();
      });

      await tcp.send({ data: packet.buffer });

    } catch (err) {
      this.showToast(false, "通信错误", "请检查服务端");
    }
  }

  // 静态图片测试逻辑
  async runStaticInference(item: TestItem) {
    if (this.isRunning) return;
    this.isRunning = true;
    this.isCameraMode = false;
    this.currentImgRes = $rawfile(item.fileName);

    try {
      const context = getContext(this);
      const imageArray = await context.resourceManager.getRawFileContent(item.fileName);
      await this.sendImageBuffer(imageArray.buffer as ArrayBuffer);
    } catch (e) {
      this.isRunning = false;
    }
  }

  // --- UI 弹窗控制逻辑 ---
  showToast(success: boolean, name: string, msg: string) {
    this.isSuccess = success;
    this.resultName = name;
    this.resultMessage = msg;
    this.showResultDialog = true;
    this.isRunning = false;

    // 3秒后自动关闭弹窗
    setTimeout(() => {
      this.showResultDialog = false;
    }, 3500);
  }

  // --- 隐藏后门逻辑 ---
  handleTitleClick() {
    this.clickCount++;
    if (this.clickCount >= 3) {
      this.showTestPanel = !this.showTestPanel; // 切换面板显示状态
      this.clickCount = 0; // 重置计数器
    }
  }

  build() {
    // 根节点：全屏黑色背景，居中对齐
    Stack({ alignContent: Alignment.Center }) {

      // ==========================================
      // 图层 1：底层硬件预览 (全屏)
      // ==========================================
      XComponent({
        id: 'cameraPreview',
        type: 'surface',
        controller: this.xComponentController
      })
        .onLoad(() => {
          let surfaceId = this.xComponentController.getXComponentSurfaceId();
          this.initCamera(surfaceId);
        })
        .width('100%')
        .aspectRatio(1.333) // 4除以3约等于1.333
        .align(Alignment.Center)

      // ==========================================
      // 图层 2：静态图片遮罩 (仅在静态模式下显示)
      // ==========================================
      if (!this.isCameraMode) {
        Image(this.currentImgRes)
          .width('100%')
          .height('100%')
          .objectFit(ImageFit.Cover)
          .backgroundColor(Color.Black)
          .onClick(() => { this.isCameraMode = true }) // 点击图片恢复相机模式
      }

      // ==========================================
      // 图层 3：考勤机 HUD 遮罩 (视觉引导)
      // ==========================================
      // 3.1 顶部状态栏
      Row() {
        Text("智能门禁系统")
          .fontColor(Color.White)
          .fontSize(20)
          .fontWeight(FontWeight.Bold)
          .onClick(() => { this.handleTitleClick() }) // 【隐藏后门】：连点3次触发
      }
      .width('100%')
      .height(60)
      .backgroundColor('rgba(0,0,0,0.5)')
      .position({ x: 0, y: 0 })
      .justifyContent(FlexAlign.Center)

      // 3.2 中央人脸对齐框
      Column()
        .width(280)
        .height(280)
        .border({ width: 3, color: this.isRunning ? Color.Yellow : Color.Green, style: BorderStyle.Dashed })
        .borderRadius(15)

      // 3.3 底部提示语
      Text(this.isRunning ? "正在核验身份，请稍候..." : "请正对屏幕，点击任意位置识别")
        .fontColor(Color.White)
        .fontSize(18)
        .backgroundColor('rgba(0,0,0,0.5)')
        .padding({ left: 20, right: 20, top: 10, bottom: 10 })
        .borderRadius(20)
        .position({ x: '50%', y: '85%' })
        .translate({ x: '-50%' })

      // ==========================================
      // 图层 4：识别结果弹窗 (动态显示)
      // ==========================================
      if (this.showResultDialog) {
        Column() {
          // 用简单的文本符号代替图片，防止找不到资源报错
          Text(this.isSuccess ? '✔️' : '❌')
            .fontSize(50)
            .fontColor(this.isSuccess ? Color.Green : Color.Red)
            .margin({ bottom: 10 })

          Text(this.resultName)
            .fontSize(26)
            .fontWeight(FontWeight.Bold)
            .fontColor(Color.White)
            .margin({ bottom: 5 })

          Text(this.resultMessage)
            .fontSize(16)
            .fontColor(Color.Gray)
        }
        .width(220)
        .height(200)
        .backgroundColor('rgba(30, 30, 30, 0.95)')
        .borderRadius(20)
        .justifyContent(FlexAlign.Center)
        .shadow({ radius: 20, color: 'rgba(0,0,0,0.5)' })
      }

      // ==========================================
      // 图层 5：隐藏的测试面板 (后门)
      // ==========================================
      if (this.showTestPanel) {
        Column() {
          Text("--- 调试模式：静态样本集 ---").fontColor(Color.White).margin({ bottom: 10 })
          Grid() {
            ForEach(this.testSet, (item: TestItem) => {
              GridItem() {
                Column() {
                  Image($rawfile(item.fileName)).width(50).height(50).borderRadius(5)
                  Text(item.label).fontSize(12).fontColor(Color.Black).margin({ top: 5 })
                }
                .padding(10).backgroundColor(Color.White).borderRadius(8)
                .onClick(() => {
                  this.showTestPanel = false; // 点击后自动收起面板
                  this.runStaticInference(item);
                })
              }
            })
          }
          .columnsTemplate('1fr 1fr 1fr')
          .rowsGap(10).columnsGap(10).width('95%').height(300)
        }
        .width('90%')
        .padding(15)
        .backgroundColor('rgba(50, 50, 50, 0.9)')
        .borderRadius(15)
        .position({ x: '5%', y: '60%' })
      }

    }
    .width('100%')
    .height('100%')
    .backgroundColor(Color.Black)
    // 【交互核心】：点击全屏任意非按钮区域，触发拍照识别
    .onClick(() => {
      if (!this.isRunning && this.isCameraMode) {
        this.captureAndRecognize();
      }
    })
  }
}
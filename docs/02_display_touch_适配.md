`docs/02_display_touch_适配.md`
> **作用**：解决屏幕显示、背光、触摸芯片驱动的适配。重点突出了 I2C 降频降扰、解决 720P 固件拉伸至 1080P 物理分辨率的数学公式、用户态 HDF 直接调用绕过符号导出失败的技术方案。


# 第二部分：显示屏 (HX8399-C) 与 触摸屏 (GT911) 驱动适配

为了给用户提供良好的直观交互，本节基于 HDF 驱动框架与底层 Linux Input 子系统，适配了 AtomPi-CA1 的 5.5 英寸 MIPI 显示屏（HX8399-C 驱动芯片）与 I2C 触摸屏（GT911）。

## 1. MIPI 屏幕背光与时序配置

在 `rk3568-mipi-atom.dtsi` 中新建显示面板子节点，绑定 `pwm5` 通道作为背光控制器。根据屏幕的数据手册（Datasheet）严格对齐电气开关逻辑和上电时序，防止初始化过快引起闪屏或花屏：

```dts
dsi0-panel {
    compatible = "simple-panel-dsi";
    reg = <0>;
    backlight = <&backlight>;
    
    // 模拟物理上电时序延时参数
    reset-delay-ms = <20>;      // 复位稳定延时
    enable-delay-ms = <120>;    // 唤醒缓冲延时
    prepare-delay-ms = <20>;    // 电源接通预留延时
    unprepare-delay-ms = <20>;  // 下电缓冲延时
    disable-delay-ms = <20>;    // 息屏禁用延时
};
```

---

## 2. GT911 触摸屏适配与物理总线抗干扰

### 2.1 锁定 I2C 设备地址 (0x5D)
* **问题现象**：设备启动时，`dmesg` 频繁报出 `I2C transfer error: -6`，检测到 GT911 的地址在 `0x14` 和 `0x5D` 之间漂移跳变。
* **根因分析**：GT911 在上电复位瞬间，通过 INT 引脚的电平状态来判定地址（高电平为 0x14，低电平为 0x5D）。原本在 Pinctrl 中设置了内部上拉 `pcfg_pull_up`，导致电平状态不确定。
* **解决方案**：在设备树中将 INT 及 RST 引脚配置为无任何内部电阻拉高的 **`pcfg_pull_none`** 模式，完全交给驱动逻辑控制。同时将 I2C5 的总线通信频率从默认的 400kHz 降低至 **100kHz**，抵抗显示屏带来的电磁辐射干扰。

```dts
&i2c5 {
    status = "okay";
    clock-frequency = <100000>; // 降频抗干扰

    gt911: gt911@5d {
        compatible = "goodix,gt911";
        reg = <0x5d>;
        interrupt-parent = <&gpio3>;
        interrupts = <RK_PA7 IRQ_TYPE_EDGE_FALLING>; // 下降沿触发
        pinctrl-names = "default";
        pinctrl-0 = <&touch_int &touch_reset>;
    };
};
```

---

## 3. 内核驱动修改：属性注入与分辨率重映射

### 3.1 注入 `INPUT_PROP_DIRECT`
由于 OpenHarmony 的多模输入服务具有严格的安全准入，不声明为直接触摸的设备（Direct）将不会被系统处理。修改 `drivers/input/touchscreen/goodix.c` 的初始化函数：
```c
set_bit(INPUT_PROP_DIRECT, ts->input_dev->propbit); // 强制声明为直接触控设备
set_bit(EV_ABS, ts->input_dev->evbit);              // 声明支持绝对坐标事件
```

### 3.2 解决“人脸触屏错位与坐标偏移”
* **物理现象**：物理屏幕的宽高像素为 1080x1920。但是触摸芯片内部烧录的固件最大输出范围为 720x1280。当点击屏幕右边缘时，上层逻辑认为只触达了约 66% 处的坐标。
* **重映射方案**：利用 OpenHarmony 的自动归一化线性拉伸机制。在内核驱动中强制写死绝对坐标的最大限额为 720 与 1280，而在 `input_config.hcs` 配置的逻辑坐标为 1080x1920。
```c
// 强制修改 goodix.c 内的分辨率限额
input_set_abs_params(ts->input_dev, ABS_MT_POSITION_X, 0, 720, 0, 0);
input_set_abs_params(ts->input_dev, ABS_MT_POSITION_Y, 0, 1280, 0, 0);
```

---

## 4. 用户态 HDF 驱动接口改造 (Bypassing dlsym Limit)

在适配 HDF 用户态输入子系统时，发现 OpenHarmony 5.0 的动态装载机制导致加载器出现 `LoadHdiImpl failed (symbol not found)`。这是由于 C++ 动态链接默认进行了符号裁剪（Strip）。

### 解决方案：静态函数直接调用
修改 `drivers/peripheral/input/hdi_service/input_interfaces_driver.cpp`，放弃使用不稳定且容易被裁剪的 `dlsym` 去查找动态符号，改用在共享库内部**通过 extern 函数直接进行绑定调用**：

```cpp
// 1. 声明外部公开的实例化接口
extern "C" OHOS::HDI::Input::V1_0::IInputInterfaces *InputInterfacesImplGetInstance(void);

static int HdfInputInterfacesDriverBind(struct HdfDeviceObject *deviceObject)
{
    // ...
    // 2. 绕过 dlopen/dlsym 的动态符号查找，安全获取实例
    auto serviceImpl = InputInterfacesImplGetInstance(); 
    // ...
}
```

---

## 5. 权限固化与 SELinux 拦截绕过

由于 OpenHarmony 进程启动速度快于 Linux 内核生成设备节点的速度，重启后 `/dev/input/eventX` 权限经常重置，导致用户态服务读取失败。

### 延时自愈修复服务
编辑系统配置文件 `device/board/hihope/rk3568/cfg/init.rk3568.cfg`，加入延时权限修复进程：
```json
"services" : [
    {
        "name" : "touch_repair",
        "path" : ["/system/bin/sh", "-c", "sleep 10; chmod -R 777 /dev/input; setenforce 0; killall input_user_host; killall multimodalinput"],
        "once" : 1,
        "uid": "root",
        "gid": ["root", "system", "shell"],
        "secon": "u:r:su:s0"
    }
],
"jobs" : [
    {
        "name" : "boot",
        "cmds" : [
            "start touch_repair"
        ]
    }
]
```
> **原理**：系统启动 10 秒（等待驱动挂载完毕）后，将 SELinux 变更为宽松模式（Permissive），重设设备读写权限，并重启输入进程栈（重新连接触摸屏数据通路）。
```
---
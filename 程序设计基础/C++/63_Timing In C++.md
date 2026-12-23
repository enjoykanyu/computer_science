### 为什么要测量时间
程序计时主要用于两类场景：
- 时间控制：经过一段时间后触发某个操作。
- 性能评估：测量代码执行时长，比较不同实现的运行表现。
  C++11 起，标准库提供了 <chrono>，日常计时不必直接调用操作系统 API。Windows 的 QueryPerformanceCounter 等平台接口仍然可用，适合需要平台特定控制的底层场景。本集主要介绍跨平台的标准库方案。
  

### 用std::chrono手动计时
先记录操作开始前和结束后的时间点，再相减得到耗时。视频中用休眠一秒作为待测操作。
```cpp

#include <chrono>
#include <iostream>
#include <thread>

using namespace std::literals::chrono_literals;

int main()
{
auto start = std::chrono::high_resolution_clock::now();

    std::this_thread::sleep_for(1s);

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<float> duration = end - start;
    std::cout << duration.count() << "s" << std::endl;
}
```
代码中的关键概念
- std::chrono::high_resolution_clock::now() 返回一个时间点，类型属于 std::chrono::time_point。类型名很长，因此视频用 auto 推导。
- end - start 得到两个时间点之间的时长，也就是 duration。
- duration.count() 取出时长中的数值。这里用 duration<float> 表示浮点数，示例按秒输出。
- std::this_thread::sleep_for(1s) 让当前线程休眠约一秒。1s 是 chrono 的时间字面量，需要引入 std::literals::chrono_literals。
  实测值不一定恰好等于 1。线程休眠受系统调度影响，计时代码本身也会产生开销。因此，sleep_for(1s) 适合演示计时 API，但休眠和计时都不能被理解为绝对精确
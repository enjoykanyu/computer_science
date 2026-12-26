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
  
### 用Timer自动测量作用域
手动计时需要重复编写开始、结束和相减逻辑。Cherno 把这些逻辑封装进 Timer 结构体：
- 构造函数执行时记录开始时间。
- 析构函数执行时记录结束时间、计算耗时并输出。
- 在待测函数开头创建一个 Timer 对象，就能测量整个函数作用域

```cpp
#include <chrono>
#include <iostream>

struct Timer
{
    std::chrono::time_point<std::chrono::steady_clock> m_Start;
    std::chrono::duration<float> m_Duration;

    Timer()
    {
        m_Start = std::chrono::steady_clock::now();
    }

    ~Timer()
    {
        auto end = std::chrono::steady_clock::now();
        m_Duration = end - m_Start;

        float ms = m_Duration.count() * 1000.0f;
        std::cout << "Timer took " << ms << "ms" << std::endl;
    }
};

void Function()
{
    Timer timer;

    for (int i = 0; i < 100; i++)
        std::cout << "Hello" << std::endl;
}

int main()
{
    Function();
}
```
成员变量不能像局部变量一样使用 auto，所以视频写出了开始时间点的具体类型：
```cpp
std::chrono::time_point<std::chrono::steady_clock> m_Start;
```
结束时间点只在析构函数里临时取得，再与开始时间相减。m_Duration.count() 给出以秒为单位的数值，乘以 1000 后转换为毫秒

为什么析构函数能计时
Timer timer; 是局部对象。程序离开 Function() 的作用域时，局部对象会自动析构，因此计时逻辑会在函数退出时运行。这利用了 C++ 的对象生命周期机制，把作用域开始映射到构造函数，把作用域结束映射到析构函数。
单位转换
视频通过“秒的数值乘以 1000”得到毫秒。也可以使用 duration_cast 转换时长单位：
```cpp
auto elapsed = end - start;

auto milliseconds =
    std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
```
若使用整数时长，转换时可能会截去小数部分。需要保留小数毫秒时，可以使用以毫秒为单位的浮点时长，例如 std::chrono::duration<float, std::milli>

### std::endl与换行符对比
运行函数，输出 100 次 "Hello"，视频中测得约 122 毫秒。接着，他将循环中的 std::endl 改为 "\n"，观察到执行时间约减少三分之一。
```cpp
// 原写法
std::cout << "Hello" << std::endl;

// 视频中的对比写法
std::cout << "Hello\n";
```
std::endl 会写入换行符并刷新输出流，"\n" 只写入换行符。频繁刷新可能增加输出开销。不过，视频中的结果取决于运行环境、输出目标和构建配置，不能直接当成普遍的性能结论

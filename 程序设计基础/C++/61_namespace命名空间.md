### namespace
两个 `print` 函数。它们目前参数类型不同，一个接收 `std::string`，另一个接收 `const char*`：

```cpp
#include <string>

namespace apple
{
    void print(const std::string& text)
    {
        // 输出 text
    }
}

namespace orange
{
    void print(const char* text)
    {
        // 反转并输出 text
    }
}
```

如果把两者的参数类型都改成 `const char*`，再移除 `apple` 和 `orange` 命名空间，就会在同一全局作用域出现两个同名、同参数类型的函数定义：

```cpp
void print(const char* text)
{
    // 第一种实现
}

void print(const char* text)
{
    // 第二种实现
}
```

这不是函数重载，因为参数列表无法区分两个函数。放在同一个翻译单元中会产生重复定义编译错误；如果分别定义在不同翻译单元中，则违反 One Definition Rule（ODR），链接器通常会报告重复符号，但 ODR 违规不保证一定产生诊断。返回类型也不能用来区分普通函数重载
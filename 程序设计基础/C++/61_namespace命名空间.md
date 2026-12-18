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

### C库的命名前缀

C 语言没有 C++ 的命名空间功能。因此 C 库常把库名或缩写直接加到公开函数名前，减少与其他库或应用代码发生名称冲突的机会。

Cherno 用 GLFW 和 OpenGL 举例：

```cpp
glfwInit();
glfwCreateWindow(...);

glBegin(...);
glEnd();
glGenVertexBuffers(...);
```

这些名字把库的标识嵌入函数名。视频用下面这种写法说明 C 库的替代做法：

```cpp
apple_print("Hello");
orange_print("Hello");
```

如果许多库都只把初始化函数叫作 `init`，组合使用时就容易出现全局名称冲突。C 库通常通过 `glfwInit` 这样的前缀降低这种风险。GLFW 是可由 C 和 C++ 使用的 C 库，它本身不能在其 C 接口中声明 C++ 命名空间。

命名空间在 C++ 中完成相同的名称隔离工作，而且不用把库名重复写进每个函数名。C++ 标准规定命名空间成员有各自的作用域和限定名；具体的链接器名称如何编码由实现的 ABI 决定，标准不规定某一种名字修饰格式

### 命名空间解决命名冲突

命名空间声明以 `namespace` 开始，后面是名称，再用花括号包住属于该命名空间的声明：

```cpp
#include <string>

namespace apple
{
    void print(const char* text)
    {
        // apple 的 print 实现
    }
}

namespace orange
{
    void print(const char* text)
    {
        // orange 的 print 实现
    }
}
```

虽然两个函数名和参数列表一样，它们的限定名不同：

```cpp
apple::print
orange::print
```

因此两套代码可以共存。视频将避免命名冲突称为命名空间的核心目的。更完整地说，命名空间也提供代码组织和限定查找的边界；但本集主要讨论的实际收益就是不同组件可使用相同的局部名称

### 用::限定要访问的名称

两个 `print` 都存在时，调用方可以明确写出所属命名空间：

```cpp
apple::print("Hello");
orange::print("Hello");
```

这里的 `::` 叫 **作用域解析运算符**（scope resolution operator）。它允许通过限定名进入命名空间作用域。多层命名空间逐层连接：

```cpp
apple::functions::Print();
```

`::` 也用于类作用域中的限定名称，例如嵌套类型、静态成员和类外的成员函数定义：

```cpp
class Renderer
{
public:
    class Config {};
    static void Initialize();
    void Draw();
};

void Renderer::Initialize() {}
void Renderer::Draw() {}

int main()
{
    Renderer::Config config;
    Renderer::Initialize();
    Renderer renderer;
    renderer.Draw();
}
```

类作用域和命名空间作用域都能用来限定名字，但类并不是命名空间。调用非静态成员函数仍然需要对象，例如 `renderer.Draw()`；`Renderer::Draw()` 在类外用于定义这个成员函数时，则是限定其所属类。

限定名的作用是把查找目标说清楚。它不会把一个函数改名，也不需要先写 `using namespace`

### using namespace`、using-declaration 与命名空间别名

```cpp
using namespace apple;

int main()
{
    print("Hello");
}
```

此处 `print` 参与非限定名查找，因此调用可以解析到 `apple::print`。如果把 `apple` 换成 `orange`，同样写出的 `print` 就来自另一个命名空间。

准确说，`using namespace apple;` 是 **using-directive**。它没有把 `apple` 中所有声明复制进当前作用域，而是让其中的名字参与非限定名查找。若作用域中另有同名声明，查找和重载决议仍可能产生歧义或选择不同候选。这与上一集讨论的风险一致。规则见 [C++ 标准草案 using-directive](https://eel.is/c++draft/namespace.udir)。

如果只想让一个名字参与非限定查找，可以使用 **using-declaration**：

```cpp
using apple::print;

int main()
{
    print("Hello");
    orange::print("Hello");
}
```

这样只引入 `apple::print` 这个名字，其他 `apple` 成员仍需写限定名。对一个 overloaded function name 来说，using-declaration 会引入该名字对应的重载集合。

还可以给命名空间建立别名：

```cpp
namespace a = apple;

int main()
{
    a::print("Hello");
}
```

`a` 是 `apple` 的别名，仍保留限定访问的清晰度，同时缩短路径。命名空间别名本身也有作用域，例如上例在命名空间作用域声明的 `a` 可用于其后代码；若把声明写在函数体内，它只在该块内可见

###  嵌套命名空间与嵌套路径别名

命名空间可以嵌套，用来把组件进一步分组：

```cpp
namespace apple
{
    namespace functions
    {
        void Print()
        {
            // ...
        }
    }
}
```

完整限定名为：

```cpp
apple::functions::Print();
```

如果只想在某个作用域省略这段路径，可以直接对嵌套命名空间使用 using-directive：

```cpp
using namespace apple::functions;

int main()
{
    Print();
}
```

也可以为完整的嵌套路径建立别名：

```cpp
namespace a = apple::functions;

int main()
{
    a::Print();
}
```

建议把别名或 using-directive 限制在尽量小的作用域。如果只在 `if` 代码块里需要，就放在那个块里；只在函数里需要，就放在函数体中。文件全局作用域应作为最后的选择，头文件中尤其要避免全局 using-directive。

如果每个文件都把命名空间里的名称无差别地带入全局查找，命名空间隔离名称的价值就会被削弱，库和应用代码仍可能因同名名称冲突

### inline namespace与C++17简写

 **inline namespace**。它允许嵌套命名空间中的成员同时通过父命名空间查找，同时保留原有嵌套限定路径。一个常见用途是库版本兼容：

```cpp
namespace library
{
    inline namespace v2
    {
        void Open();
    }
}

library::Open();    // 可通过父命名空间访问
library::v2::Open();
```

inline namespace 不是 `using namespace` 的拼写替代。它是命名空间定义上的语言特性，影响特定的限定查找和 argument-dependent lookup（ADL）规则。C++11 起支持。标准规则见 [C++ 标准草案 inline namespace](https://eel.is/c++draft/namespace.def)。

从 C++17 起，可以用一行声明嵌套命名空间：

```cpp
namespace apple::functions
{
    void Print()
    {
        // ...
    }
}
```

它等价于前面逐层嵌套的写法。旧编译器或使用低于 C++17 的语言模式时，可能不支持这种声明形式

### 把项目代码放入命名空间

规模稍大的正规项目应把自己的代码放进项目命名空间。标准库的名称通常通过 `std::` 与项目代码区分；引入 C 库时，其 C 接口没有 C++ namespace 来隔离全局名称，因此仍需注意和项目公开名称发生冲突的可能。

例如，把项目接口放入自己的命名空间：

```cpp
namespace my_game
{
    void Initialize();
    void Render();
}

my_game::Initialize();
```

若 C++ 工程需要使用 C 库，可以在自己的 C++ 包装层中把接口整理到项目命名空间下，但C头文件本身仍需保持C兼容语法
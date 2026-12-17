# lambda表达式
传统函数
```cpp
void PrintValue(int value)
{
    std::cout << "Value: " << value << std::endl;
}
```

lambda表达式
```cpp
[](int value)
{
    std::cout << "Value: " << value << std::endl;
}
```

Lambda 适合以下场景：
- 函数逻辑只使用一次
- 只希望在某个 API 调用处提供一段行为
- 需要把函数作为参数传递
- 希望延迟到某个时机再执行代码
- 不想为了几行逻辑额外声明一个全局或局部具名函数


ambda 在源码中没有名字，但它并不是“没有函数实体”。标准规定，Lambda 会产生一个唯一的、未命名的闭包类型，函数体对应这个类型的调用运算符 operator()。捕获的变量会成为这个闭包对象的一部分。

因此：
```cpp
auto lambda = [](int value)
{
    std::cout << value << std::endl;
};
```
这里的 lambda 实际上是一个匿名闭包对象，而不是普通函数指针

### lambda用法
```cpp
#include <iostream>
#include <vector>

void ForEach(const std::vector<int>& values, void(*func)(int))
{
    for (int value : values)
    {
        func(value);
    }
}
```

foreach接受两个参数
第二个参数是函数指针，表示：
- 返回值类型必须是 void
- 必须接收一个 int
- 函数体由调用者传入
  调用时可以直接传入 Lambda：
  
```cpp
std::vector<int> values = { 1, 5, 4, 2, 3 };

ForEach(values, [](int value)
{
    std::cout << "Value: " << value << std::endl;
});
```
foreach内部执行
```cpp
for (int value : values)
{
    func(value);
}
```

当 value 依次取出 1、5、4、2、3 时，`func(value)` 就会调用传入的 Lambda

这里函数指针规定了 Lambda 必须满足的签名：
void(int)

所以 Lambda 的形参必须是 int，并且不能返回其他类型。

这体现了 Lambda 的一个重要用途。调用方只需要说明“遍历时执行什么”，`ForEach` 自己决定“什么时候执行”。这就是回调函数和延迟执行的基本思想。

事件系统、线程任务、按钮点击处理、定时器回调，都可以使用相同模式：
```cpp
RegisterCallback([]()
{
    std::cout << "Event happened" << std::endl;
});
```


### Lambda 的语法

将Lambda 存入`auto`变量，再把它传给 `ForEach`：

```cpp
auto lambda = [](int value)
{
    std::cout << "Value: " << value << std::endl;
};

ForEach(values, lambda);
```

`auto` 用于推导编译器生成的匿名闭包类型。常见完整形式如下：

```cpp
[captures](parameters) mutable constexpr noexcept -> return_type
{
    // 函数体
}
```

方括号是捕获列表，圆括号是参数列表，花括号是函数体。`mutable`、`constexpr`、`noexcept` 和显式返回类型都是可选语法，实际可用形式取决于 C++ 版本和具体上下文。返回类型通常可以由编译器推导：

```cpp
auto doubleValue = [](int value)
{
    return value * 2;
};
```

也可以写明返回类型：

```cpp
auto doubleValue = [](int value) -> int
{
    return value * 2;
};
```

捕获列表由零个或多个逗号分隔的捕获项组成。常见形式：

```cpp
[]          // 不捕获外部局部变量
[a]         // 按值捕获 a
[&a]        // 按引用捕获 a
[=]         // 对 odr-use 的外部局部变量按值捕获
[&]         // 对 odr-use 的外部局部变量按引用捕获
[this]      // 捕获 this 指针
```

可以混合默认捕获与显式捕获：

```cpp
[=, &b]     // 默认按值，b 按引用
[&, a]      // 默认按引用，a 按值
```

默认捕获只作用于 Lambda 实际使用且允许捕获的外层变量，不代表程序中所有变量都被无条件复制或引用。全局变量和静态存储期变量通常不需要捕获。

## 捕获外部变量

以外层变量 `a` 为例：

```cpp
int a = 5;

auto lambda = [](int value)
{
    std::cout << a << std::endl; // 错误：a 没有被捕获
};
```

Lambda 可能在之后才被调用，外层变量不会自动成为闭包状态，因此必须在捕获列表中说明如何访问它。

### 按值捕获

```cpp
int a = 5;

auto lambda = [a](int value)
{
    std::cout << a << std::endl;
};
```

`a` 的值在 Lambda 创建时被复制进闭包。之后外部 `a` 的变化不会更新这个副本。

### 按引用捕获

```cpp
int a = 5;

auto lambda = [&a](int value)
{
    std::cout << a << std::endl;
};
```

Lambda 访问外部原变量，因此也可以修改它：

```cpp
auto lambda = [&a]()
{
    a = 10;
};
```

引用捕获适合避免复制大型对象或确实需要修改原对象的场景，但被引用对象必须活得比 Lambda 的调用时间更久。例如，若将引用捕获的 Lambda 保存起来，外层局部变量离开作用域后再调用，就会访问悬空引用：

```cpp
std::function<void()> callback;

{
    int value = 5;
    callback = [&value]()
    {
        std::cout << value << std::endl;
    };
}

callback(); // value 已销毁，引用悬空
```

成员函数中的 `[this]` 捕获的是当前对象指针，Lambda 可通过它访问成员；调用 Lambda 时对象仍须有效。较新的 C++ 版本还提供 `[*this]`，可将当前对象复制进闭包。

## 捕获Lambda与原生函数指针

无捕获 Lambda 可以传给匹配的原生函数指针：

```cpp
ForEach(values, [](int value)
{
    std::cout << value << std::endl;
});
```

捕获变量后则不行：

```cpp
int a = 5;

ForEach(values, [a](int value)
{
    std::cout << a << std::endl;
});
```

原生函数指针只表示函数入口地址，没有空间携带 Lambda 的捕获状态。捕获 Lambda 则是带状态的闭包对象，里面既有调用逻辑，也保存捕获的数据，因此不是普通函数指针。


## 用`std::function`接收可调用对象

Cherno 将回调参数换成 `std::function`，并包含 `<functional>`：

```cpp
#include <functional>

void ForEach(
    const std::vector<int>& values,
    const std::function<void(int)>& func)
{
    for (int value : values)
    {
        func(value);
    }
}
```

`std::function<void(int)>` 是一个可调用对象包装器，签名表示返回 `void`、接收一个 `int`。它可以保存函数指针、Lambda、重载了 `operator()` 的函子等，因此能接收捕获 Lambda：

```cpp
int a = 5;

ForEach(values, [a](int value)
{
    std::cout << "a = " << a << ", value = " << value << std::endl;
});
```

`std::function` 通过类型擦除隐藏实际可调用对象的具体类型，方便统一接口，但可能带来间接调用和存储开销。另一种常见接口是模板参数：

```cpp
template<typename Function>
void ForEach(const std::vector<int>& values, Function func)
{
    for (int value : values)
    {
        func(value);
    }
}
```

这里模板直接以实际 Lambda 闭包类型实例化，不需要类型擦除。视频此处着重说明：捕获 Lambda 不能交给原生函数指针，而可交给能够保存一般可调用对象的接口。

## mutable与值捕获副本

按值捕获后，默认不能修改闭包中的捕获副本：

```cpp
int a = 5;

auto lambda = [a]()
{
    a = 10; // 默认不允许
};
```

原因是 Lambda 的调用运算符默认是 `const` 的，按值捕获的闭包成员不能在该 `const` 调用运算符中被修改。加上 `mutable` 后，调用运算符不再是 `const`：

```cpp
int a = 5;

auto lambda = [a]() mutable
{
    a = 10;
};

lambda();
// 外部 a 仍然是 5，修改的是闭包里的副本
```

`mutable` 不会把值捕获变成引用捕获。需要修改外部变量时应当按引用捕获：

```cpp
int a = 5;

auto lambda = [&a]()
{
    a = 10;
};

lambda(); // 外部 a 变成 10
```

值捕获副本可以作为 Lambda 的内部状态，在多次调用间保留：

```cpp
auto counter = [count = 0]() mutable
{
    return ++count;
};

std::cout << counter() << std::endl; // 1
std::cout << counter() << std::endl; // 2
std::cout << counter() << std::endl; // 3
```

`constexpr` 是 Lambda 可用的说明符之一。符合常量表达式要求的 Lambda 可用于编译期计算：

```cpp
constexpr auto square = [](int value)
{
    return value * value;
};

constexpr int result = square(5);
```

## 使用std::find_if 查找元素

使用 `<algorithm>` 中的 `std::find_if`：

```cpp
#include <algorithm>

std::vector<int> values = { 1, 5, 4, 2, 3 };

auto it = std::find_if(
    values.begin(),
    values.end(),
    [](int value)
    {
        return value > 3;
    }
);
```

`std::find_if(first, last, predicate)` 接收一个半开迭代器范围 `[first, last)` 和一个谓词。谓词对范围中的元素依次调用，并返回可转换为 `bool` 的结果。首次返回 `true` 时，算法返回指向该元素的迭代器。

对于 `{ 1, 5, 4, 2, 3 }`，检查过程是：

```text
1 > 3  → false
5 > 3  → true
```

所以 `it` 指向 `5`。若没有元素满足条件，返回值是 `values.end()`，因此应先检查再解引用：

```cpp
if (it != values.end())
{
    std::cout << *it << std::endl;
}
```

`values.end()` 是尾后迭代器，不能解引用。该算法按迭代器顺序查找，最多检查范围中的每个元素。

这个例子展示了 Lambda 为什么适合算法：判断条件只在此处使用，将它直接写成谓词，比为 `value > 3` 单独定义一个具名函数更贴近调用意图。

## 总结
```text
函数指针
  → 将函数行为作为参数传入
  → Lambda 在调用点定义这段行为
  → 捕获列表把外部变量带入闭包
  → 有捕获的 Lambda 是带状态的闭包对象
  → 原生函数指针不能保存这种状态
  → 用 std::function 或模板接收可调用对象
  → std::find_if 把 Lambda 当作谓词执行
```

需要牢记的区别：

```cpp
[]         // 无捕获 Lambda，可转换为匹配的函数指针
[a]        // 按值捕获，闭包保存 a 的副本
[&a]       // 按引用捕获，使用外部原变量并关注生命周期
mutable    // 允许修改闭包中按值捕获的副本

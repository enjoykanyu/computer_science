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
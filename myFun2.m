function res = myFun1(x,i)
    if i > 0
        res = x(i);
    else
        res = -1*x(-i);
    end
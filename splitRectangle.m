function [lb1,ub1,lb2,ub2] = splitRectangle(lb,ub)
    lb1 = lb;ub1 = ub;lb2 = lb;ub2 = ub;
    diff = 0;
    index = 1;
    for i = 1 : length(lb);
        temp = ub(i) - lb(i);
        if(temp > diff)
            diff = temp;
            index = i
        end
    end
    ub1(index) = ub1(index) - (ub(index) - lb(index))/2;
    lb2(index) = ub1(index);
end
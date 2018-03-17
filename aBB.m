function res = aBB(x,f,constraints,lb,ub,sz,vars)
    res = 'unknown';
    UBD = realmax('double');LBD = realmin('double');
    e = 0.1;
    C = {};
    x0 = lb;
    count = 1;
    maxCount = 10;
    saveLBD = [];
    saveUBD = [];
    while(UBD - LBD >= e)
        [x,sol] = fmincon(@(x) myFun1(x,f,sz),lb,[],[],[],[],lb,ub,@(x) myCon1(x,constraints,sz));
        if(sol <= 0)
            res = 'sat';
            return;
        end
        UBD = min(UBD,sol)
        saveUBD(count) = UBD;
        [lb1,ub1,lb2,ub2] = splitRectangle(lb,ub);
        f_conv1 = convexRelaxation(x,f,lb1,ub1,sz,vars);
        constraints_conv1 = convexRelaxation(x,constraints,lb1,ub1,sz,vars);
        [x,fval] = fmincon(@(x) myFun1(x,f_conv1,sz),lb1,[],[],[],[],lb1,ub1,@(x) myCon1(x,constraints_conv1,sz));
        [rows,cols] = size(C);
        cols = cols + 1;
        if(fval < UBD)
            C(1,cols) = {fval};
            C(2,cols) = {x};
            C(3,cols) = {lb1};
            C(4,cols) = {ub1};
            cols = cols + 1;
        end
        f_conv2 = convexRelaxation(x,f,lb2,ub2,sz,vars);
        constraints_conv2 = convexRelaxation(x,constraints,lb2,ub2,sz,vars);
        [x,fval] = fmincon(@(x) myFun1(x,f_conv2,sz),lb2,[],[],[],[],lb2,ub2,@(x) myCon1(x,constraints_conv2,sz));
        if(fval < UBD)
            C(1,cols) = {fval};
            C(2,cols) = {x};
            C(3,cols) = {lb2};
            C(4,cols) = {ub2};
        end
        firstRow = cell2mat(C(1,:));
        index = find(firstRow == min(firstRow));
        LBD = C{1,index};
        saveLBD(count) = LBD;
        if(LBD > 0)
            res = 'unsat';
            return;
        end
        x0 = C{2,index};
        lb = C{3,index};
        ub = C{4,index};
        %celldisp(C)
        C(:,index) = [];
        %celldisp(C)
        if(count == maxCount)
            break;
        end
        count = count + 1
        %saveLBD
        %saveUBD
    end
end
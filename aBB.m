function [res,x0] = aBB(x,f,constraints,lb,ub,vars,init)
    f = expand(simplify(f))
    for i = 1 : length(constraints)
        constraints(i) = simplify(constraints(i));
    end
    res = 'unknown';
    UBD = realmax('double');LBD = realmin('double');
    e = 0.001;
    C = {};%two matrix result
    count = 1;
    maxCount = 10;
    saveLBD = [];
    saveUBD = [];
    options = optimoptions(@fmincon,'Display','off','Diagnostics','off');
    x0 = init;
    while(UBD - LBD >= e)
        x0
        [x,sol] = fmincon(@(x) myFun1(x,f),x0,[],[],[],[],lb,ub,@(x) myCon1(x,constraints),options);
        if(sol <= 0)
            res = 'sat';
            x0 = x;
            saveLBD
            saveUBD
            count
            return;
        end
        UBD = min(UBD,sol)
        saveUBD(count) = UBD;
        [lb1,ub1,lb2,ub2] = splitRectangle(lb,ub);
        f_conv1 = convexRelaxation(x,f,lb1,ub1,vars);
        constraints_conv1 = convexRelaxation(x,constraints,lb1,ub1,vars);
        %get the initial point
        init1 = getInitialPoint(lb1,ub1);        
        [x,fval,exitflag] = fmincon(@(x) myFun1(x,f_conv1),init1,[],[],[],[],lb1,ub1,@(x) myCon1(x,constraints_conv1),options);
        [rows,cols] = size(C);
        cols = cols + 1;
        if(exitflag > 0 && abs(fval - UBD) <= 0.001)
            C(1,cols) = {fval};
            C(2,cols) = {x};
            C(3,cols) = {lb1};
            C(4,cols) = {ub1};
            cols = cols + 1;
        end
        f_conv2 = convexRelaxation(x,f,lb2,ub2,vars);
        constraints_conv2 = convexRelaxation(x,constraints,lb2,ub2,vars);
        init2 = getInitialPoint(lb2,ub2); 
        [x,fval,exitflag] = fmincon(@(x) myFun1(x,f_conv2),x0,[],[],[],[],lb2,ub2,@(x) myCon1(x,constraints_conv2),options);
        if(exitflag > 0 && abs(fval - UBD) <= 0.001)
            C(1,cols) = {fval};
            C(2,cols) = {x};
            C(3,cols) = {lb2};
            C(4,cols) = {ub2};
        end
        if(isempty(C))
            res = 'unknown';
            return;
        end
        firstRow = cell2mat(C(1,:));
        index = find(firstRow == min(firstRow));%find the smallest LBD
        LBD = C{1,index}
        saveLBD(count) = LBD;
        if(LBD > 0)
            res = 'unsat';
            saveLBD
            saveUBD
            count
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
function RESULT = main(str)
%replace the FLOAT_a .. float_g to x1 .. x7
    RESULT = 0;
    sz = 10;
    for i=1:sz
        syms (['x',num2str(i)]);
    end    
    for  i = 'a' : 'g'
        if(~isempty(strfind(str,['FLOAT_',i])))  
            str = strrep(str,['FLOAT_',i],['x',num2str(i - 'a' + 1)]);
        elseif(~isempty(strfind(str,['DOUBLE_',i])))
            str = strrep(str,['DOUBLE_',i],['x',num2str(i - 'a' + 1)]);
        end
    end
    str = deblank(str);
    array = regexp(str, ',', 'split');
    
        flagForOR = true;
        func = array(length(array));
        funcList = regexp(func,'or','split');
        for i = 1 : length(funcList{1})
            array{length(array)} = funcList{1}{i};
            constraints = sym(zeros(length(array),1));
            for i = 1 : length(array)
                constraints(i) = array(i);
            end
            isPolynomialFlag = 1;
            maxTimes = 0; %the highest times for a polynomial
            for i = 1 : length(constraints)
                constraints(i)
                [res,times] = isPolynomial(constraints(i));
                maxTimes = max(times,maxTimes);
                if ~res 
                    isPolynomialFlag = 0;
                    break;
                end
            end
            if isPolynomialFlag == 1 && length(constraints) >=2 && maxTimes > 3
                f = constraints(length(constraints));
                constraints(length(constraints)) = [];
                for i = 1 : length(constraints)
                    constraints(i) = -1*constraints(i);
                end
                res = KVH(f,constraints,maxTimes)
                isReturnRange = 0;
                lb = 0;
                ub = 0;
                x0 = 0;
            else
                [res,isReturnRange,lb,ub,x0] = classification(constraints)
            end
            if ~strcmp(res,'unsat')
                flagForOR = false;
                break;
            end
        end
   
    if flagForOR && isReturnRange == 0
        RESULT = 1;
    end
    output = '/path/to/Documents/Klee/klee-last/result';
    fid_output = fopen(output,'a');
    fprintf(fid_output,'%s\n',res);
    fprintf(fid_output,'%d\n',isReturnRange);
    fclose(fid_output);
    dlmwrite(output,lb,'delimiter',' ','-append');
    dlmwrite(output,ub,'delimiter',' ','-append');
    dlmwrite(output,x0,'delimiter',' ','-append');
end

